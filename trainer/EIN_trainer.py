import torch.nn.functional as F
import numpy as np
import torch
from collections import defaultdict
from utils.earlystopping import EarlyStopping
from torch_geometric.loader import DataLoader
from utils.dataloader import *
import time
import os
import json
from utils.word2vec import *
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
from utils.checkpoint_average import average_checkpoints, AVERAGE_SELECTORS, DEFAULT_TARGETS

from utils.logger import (
    get_logger, 
    get_log_dir,
)


SELECTION_METRIC_MODES = {
    'val_loss': 'min',
    'val_acc': 'max',
    'val_auc': 'max',
    'val_f1': 'max',
}


class EINTrainer(object):
    def __init__(self, datasets, model, optimizer, args, device):
        super(EINTrainer, self).__init__()
        self.model = model 
        self.optimizer = optimizer
        self.device = device
        self.args = args

        train_dataset, val_dataset, test_dataset = datasets

        loader_kwargs = self._loader_kwargs()
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            **loader_kwargs
        )
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            **loader_kwargs
        )
        self.test_loader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            **loader_kwargs
        )
        
        self.train_per_epoch = len(self.train_loader)

        # log
        args.log_dir = get_log_dir(args)
        if self._as_bool(getattr(args, 'eval_only', False)):
            early_test_root = str(getattr(args, 'early_test_root', '')).rstrip('/\\')
            cutoff_name = os.path.basename(early_test_root) or 'test'
            args.log_dir = os.path.join(
                args.log_dir,
                'early_detection',
                cutoff_name,
            )
        if os.path.isdir(args.log_dir) == False and not args.debug:
            os.makedirs(args.log_dir, exist_ok=True)
        self.logger = get_logger(args.log_dir, name=args.log_dir, debug=args.debug)
        self.best_path = os.path.join(self.args.log_dir, 'best_model.pth')
        
        self.logger.info('Experiment log path in: {}'.format(args.log_dir))
        self.logger.info('Experiment configs are: {}'.format(args))
        self.logger.info(
            'Runtime device: {} | pin_memory: {} | non_blocking transfer: {}'.format(
                self.device,
                self.device.type == 'cuda',
                self.device.type == 'cuda',
            )
        )
        self.tb_writer = None
        self.tb_log_dir = None
        self._last_completed_epoch = 0
        self._init_tensorboard()

    @staticmethod
    def _as_bool(value):
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {'1', 'true', 'yes', 'y', 'on'}
        return bool(value)

    def _use_tensorboard(self):
        for name in ('use_tensorboard', 'enable_tensorboard', 'tensorboard'):
            if hasattr(self.args, name):
                return self._as_bool(getattr(self.args, name))
        return False

    def _init_tensorboard(self):
        if not self._use_tensorboard():
            return

        try:
            from torch.utils.tensorboard import SummaryWriter
        except (ImportError, ModuleNotFoundError) as exc:
            self.logger.warning(
                'TensorBoard requested but torch.utils.tensorboard is unavailable: {}'.format(exc)
            )
            return

        tb_log_dir = getattr(self.args, 'tensorboard_log_dir', None)
        if tb_log_dir is None or str(tb_log_dir).strip() == '':
            tb_log_dir = os.path.join(self.args.log_dir, 'tensorboard')
        else:
            tb_log_dir = str(tb_log_dir).strip()
            if not os.path.isabs(tb_log_dir):
                tb_log_dir = os.path.join(self.args.log_dir, tb_log_dir)

        os.makedirs(tb_log_dir, exist_ok=True)
        flush_secs = int(getattr(self.args, 'tensorboard_flush_secs', 30))
        self.tb_writer = SummaryWriter(log_dir=tb_log_dir, flush_secs=flush_secs)
        self.tb_log_dir = tb_log_dir
        self.logger.info('TensorBoard log path in: {}'.format(tb_log_dir))
        self._write_tensorboard_config()

    def _write_tensorboard_config(self):
        if self.tb_writer is None:
            return
        config_lines = []
        for key, value in sorted(vars(self.args).items()):
            config_lines.append('{}: {}'.format(key, value))
        self.tb_writer.add_text('config/args', '\n'.join(config_lines), 0)

    def _tb_add_scalar(self, tag, value, step):
        if self.tb_writer is None or value is None:
            return
        try:
            value = float(value)
        except (TypeError, ValueError):
            return
        if np.isnan(value) or np.isinf(value):
            return
        self.tb_writer.add_scalar(tag, value, step)

    def _tb_add_diagnostics(self, prefix, diagnostics, epoch):
        for name, value in diagnostics.items():
            self._tb_add_scalar('ds/{}/{}'.format(prefix, name), value, epoch)

    def _tb_log_learning_rates(self, epoch):
        if self.tb_writer is None:
            return
        for index, param_group in enumerate(self.optimizer.param_groups):
            self._tb_add_scalar(
                'lr/group_{}'.format(index),
                param_group.get('lr'),
                epoch,
            )

    def _tensor_mean(self, value):
        if value is None:
            return None
        if torch.is_tensor(value):
            if value.numel() == 0:
                return None
            return value.detach().float().mean().item()
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _model_diagnostics(self):
        diagnostics = {}
        if getattr(getattr(self.model, 'args', None), 'base_model', None) == 'StanceClusterGAT':
            # 只记录标量摘要；节点分簇和逐边权重仍通过 get_diagnostics 手动查看。
            values = self.model.get_diagnostics()
            for name in ('metric_loss', 'assignment_loss', 'diversity_loss',
                         'cluster_effective_count', 'stance_coverage',
                         'camp_pool_loss', 'camp_label_coverage'):
                value = self._tensor_mean(values.get(name))
                if value is not None:
                    diagnostics['scgat_' + name] = value
            attention = values.get('view_attention')
            if torch.is_tensor(attention) and attention.numel():
                diagnostics['scgat_topology_weight'] = attention[:, 0].float().mean().item()
                diagnostics['scgat_text_weight'] = attention[:, 1].float().mean().item()
        if getattr(self.model, 'reliable_fusion', None) is not None:
            values = self.model.get_diagnostics()
            for name in ('topology_entropy',
                         'bank_reference_count', 'bank_reference_entropy', 'bank_size',
                         'bank_supervision_rate', 'topology_ce', 'text_ce', 'bank_ce'):
                value = self._tensor_mean(values.get(name))
                if value is not None:
                    diagnostics['dignn_' + name] = value

        edge_unknown = self._tensor_mean(
            getattr(self.model, '_last_edge_unknown_mass', None)
        )
        if edge_unknown is not None:
            diagnostics['edge_unknown_mass'] = edge_unknown

        global_conflict = self._tensor_mean(
            getattr(self.model, '_last_global_ds_conflict', None)
        )
        if global_conflict is not None:
            diagnostics['global_conflict'] = global_conflict

        global_masses = getattr(self.model, '_last_global_ds_masses', None)
        if torch.is_tensor(global_masses) and global_masses.numel() > 0:
            diagnostics['global_unknown_mass'] = (
                global_masses.detach().float()[..., -1].mean().item()
            )

        branch_masses = getattr(self.model, '_last_global_ds_branch_masses', None)
        if torch.is_tensor(branch_masses) and branch_masses.numel() > 0:
            diagnostics['global_branch_unknown_mass'] = (
                branch_masses.detach().float()[..., -1].mean().item()
            )

        conflict_field = getattr(self.model, '_last_conflict_field', None)
        if torch.is_tensor(conflict_field) and conflict_field.numel() > 0:
            diagnostics['conflict_field_abs'] = (
                conflict_field.detach().float().abs().mean().item()
            )

        conflict_intensity = getattr(
            self.model,
            '_last_conflict_intensity',
            None,
        )
        if (
            torch.is_tensor(conflict_intensity)
            and conflict_intensity.numel() > 0
        ):
            diagnostics['conflict_intensity'] = (
                conflict_intensity.detach().float().mean().item()
            )

        conflict_high_frequency = getattr(
            self.model,
            '_last_conflict_high_frequency',
            None,
        )
        if (
            torch.is_tensor(conflict_high_frequency)
            and conflict_high_frequency.numel() > 0
        ):
            diagnostics['conflict_high_frequency'] = (
                conflict_high_frequency.detach().float().mean().item()
            )

        conflict_keep_probability = getattr(
            self.model,
            '_last_conflict_keep_probability',
            None,
        )
        if (
            torch.is_tensor(conflict_keep_probability)
            and conflict_keep_probability.numel() > 0
        ):
            diagnostics['conflict_keep_probability'] = (
                conflict_keep_probability.detach().float().mean().item()
            )

        conflict_keep_sample = getattr(
            self.model,
            '_last_conflict_keep_sample',
            None,
        )
        if (
            torch.is_tensor(conflict_keep_sample)
            and conflict_keep_sample.numel() > 0
        ):
            diagnostics['conflict_keep_sample'] = (
                conflict_keep_sample.detach().float().mean().item()
            )

        conflict_node_gate = getattr(
            self.model,
            '_last_conflict_node_gate',
            None,
        )
        if (
            torch.is_tensor(conflict_node_gate)
            and conflict_node_gate.numel() > 0
        ):
            diagnostics['conflict_node_gate'] = (
                conflict_node_gate.detach().float().mean().item()
            )

        conflict_attention_received = getattr(
            self.model,
            '_last_conflict_attention_received',
            None,
        )
        if (
            torch.is_tensor(conflict_attention_received)
            and conflict_attention_received.numel() > 0
        ):
            attention = conflict_attention_received.detach().float()
            diagnostics['conflict_attention_received_mean'] = (
                attention.mean().item()
            )
            diagnostics['conflict_attention_received_max'] = (
                attention.max().item()
            )

        conflict_node_importance = getattr(
            self.model,
            '_last_conflict_node_importance',
            None,
        )
        if (
            torch.is_tensor(conflict_node_importance)
            and conflict_node_importance.numel() > 0
        ):
            importance = conflict_node_importance.detach().float()
            diagnostics['conflict_node_importance_mean'] = (
                importance.mean().item()
            )
            diagnostics['conflict_node_importance_max'] = (
                importance.max().item()
            )

        evidence_sufficiency = self._tensor_mean(
            getattr(
                self.model,
                '_last_semantic_tree_evidence_sufficiency_loss',
                None,
            )
        )
        if evidence_sufficiency is not None:
            diagnostics['semantic_tree_evidence_sufficiency_loss'] = (
                evidence_sufficiency
            )

        evidence_rank = self._tensor_mean(
            getattr(
                self.model,
                '_last_semantic_tree_evidence_rank_loss',
                None,
            )
        )
        if evidence_rank is not None:
            diagnostics['semantic_tree_evidence_rank_loss'] = evidence_rank

        conditional_redundancy = self._tensor_mean(
            getattr(
                self.model,
                '_last_semantic_tree_conditional_redundancy_loss',
                None,
            )
        )
        if conditional_redundancy is not None:
            diagnostics['semantic_tree_conditional_redundancy_loss'] = (
                conditional_redundancy
            )

        evidence_residual_scale = self._tensor_mean(
            getattr(
                self.model,
                '_last_semantic_tree_evidence_residual_scale',
                None,
            )
        )
        if evidence_residual_scale is not None:
            diagnostics['semantic_tree_evidence_residual_scale'] = (
                evidence_residual_scale
            )

        for field, name in (
            (
                '_last_dual_channel_supcon_loss',
                'dual_channel_supcon_loss',
            ),
            ('_last_support_supcon_loss', 'support_supcon_loss'),
            ('_last_deny_supcon_loss', 'deny_supcon_loss'),
            (
                '_last_dual_channel_supcon_valid_anchor_rate',
                'dual_channel_supcon_valid_anchor_rate',
            ),
        ):
            value = self._tensor_mean(getattr(self.model, field, None))
            if value is not None:
                diagnostics[name] = value

        for field, name in (
            (
                '_last_semantic_tree_reliability_hinge_loss',
                'semantic_tree_reliability_hinge_loss',
            ),
            (
                '_last_semantic_tree_reliability_hinge_raw_loss',
                'semantic_tree_reliability_hinge_raw_loss',
            ),
            (
                '_last_semantic_tree_reliable_ce',
                'semantic_tree_reliable_ce',
            ),
            (
                '_last_semantic_tree_uncertain_ce',
                'semantic_tree_uncertain_ce',
            ),
            (
                '_last_semantic_tree_reliability_hinge_active_rate',
                'semantic_tree_reliability_hinge_active_rate',
            ),
        ):
            value = self._tensor_mean(getattr(self.model, field, None))
            if value is not None:
                diagnostics[name] = value

        for field, name in (
            ('_last_relation_loss', 'stance_relation_loss'),
            ('_last_attention_kl', 'stance_attention_kl'),
            ('_last_kl_weight', 'stance_attention_kl_weight'),
        ):
            value = self._tensor_mean(getattr(self.model, field, None))
            if value is not None:
                diagnostics[name] = value

        return diagnostics

    def _accumulate_diagnostics(self, sums, counts):
        for name, value in self._model_diagnostics().items():
            sums[name] += value
            counts[name] += 1
        if getattr(self.model, 'reliable_fusion', None) is not None:
            # Rates/conditional accuracy use sample counts, not batch means.
            values = self.model.get_diagnostics()
            for source, name in (
                    ('topology_gate', 'dignn_gate_rate'),
                    ('topology_correct', 'dignn_topology_accuracy'),
                    ('topology_gated_correct', 'dignn_topology_gated_accuracy'),
                    ('guidance_correctness_gain', 'dignn_guidance_accuracy_gain'),
                    ('guidance_gated_gain', 'dignn_guidance_gated_accuracy_gain')):
                value = values.get(source)
                if value is not None:
                    sums[name] += value.float().sum().item()
                    counts[name] += value.numel()

    @staticmethod
    def _average_diagnostics(sums, counts):
        averaged = {}
        for name, total in sums.items():
            count = counts.get(name, 0)
            if count > 0:
                averaged[name] = total / count
        return averaged

    def _write_train_tensorboard(self, epoch, metrics, diagnostics):
        self._tb_add_scalar('loss/train_total', metrics.get('train_loss'), epoch)
        self._tb_add_scalar(
            'loss/train_classification',
            metrics.get('train_classification_loss'),
            epoch,
        )
        self._tb_add_scalar(
            'loss/train_physics',
            metrics.get('train_physics_loss'),
            epoch,
        )
        self._tb_add_scalar(
            'loss/train_auxiliary',
            metrics.get('train_auxiliary_loss'),
            epoch,
        )
        self._tb_add_diagnostics('train', diagnostics, epoch)
        self._tb_log_learning_rates(epoch)

    def _write_val_tensorboard(self, epoch, metrics, diagnostics):
        self._tb_add_scalar('loss/val', metrics.get('val_loss'), epoch)
        self._tb_add_scalar('metrics/val_acc', metrics.get('val_acc'), epoch)
        self._tb_add_scalar('metrics/val_auc', metrics.get('val_auc'), epoch)
        self._tb_add_scalar('metrics/val_f1', metrics.get('val_f1'), epoch)
        self._tb_add_diagnostics('val', diagnostics, epoch)

    def _write_test_tensorboard(self, metrics):
        step = getattr(self, '_last_completed_epoch', 0)
        self._tb_add_scalar('metrics/test_acc', metrics.get('acc'), step)
        self._tb_add_scalar('metrics/test_auc', metrics.get('auc'), step)
        self._tb_add_scalar('metrics/test_f1', metrics.get('f1'), step)

    def close_tensorboard(self):
        if self.tb_writer is None:
            return
        self.tb_writer.flush()
        self.tb_writer.close()
        self.tb_writer = None

    def _loader_kwargs(self):
        num_workers = max(0, int(getattr(self.args, 'num_workers', 0)))
        kwargs = {
            'num_workers': num_workers,
            'pin_memory': self.device.type == 'cuda',
        }
        if num_workers > 0:
            kwargs['persistent_workers'] = bool(
                getattr(self.args, 'persistent_workers', True)
            )
        return kwargs

    def _move_to_device(self, data):
        return data.to(
            self.device,
            non_blocking=self.device.type == 'cuda',
        )

    def get_selection_metric(self):
        metric = getattr(self.args, 'selection_metric', 'val_loss')
        if metric is None:
            metric = 'val_loss'
        metric = str(metric).strip()
        if metric not in SELECTION_METRIC_MODES:
            raise ValueError(
                'selection_metric must be one of {}, got {}'.format(
                    sorted(SELECTION_METRIC_MODES), metric
                )
            )
        return metric

    def _average_selectors(self):
        selectors = getattr(self.args, 'checkpoint_average_metrics', None)
        if not selectors:
            return []
        if not isinstance(selectors, (list, tuple)) or any(
                key not in AVERAGE_SELECTORS for key in selectors):
            raise ValueError('checkpoint_average_metrics must be a list drawn from {}'.format(
                AVERAGE_SELECTORS))
        return list(dict.fromkeys(selectors))

    def _record_average_candidates(self, val_metrics, epoch):
        selectors = self._average_selectors()
        if not selectors:
            return
        values = {key: float(val_metrics['val_' + key]) for key in ('loss', 'acc', 'auc', 'f1')}
        values['target_score'] = min(values[key] / target for key, target in DEFAULT_TARGETS.items())
        best = getattr(self, '_checkpoint_average_best', {})
        directory = os.path.join(self.args.log_dir, 'average_candidates')
        os.makedirs(directory, exist_ok=True)
        for key in selectors:
            if not np.isfinite(values[key]):
                raise ValueError('Nonfinite checkpoint averaging metric: {}'.format(key))
            previous = best.get(key)
            improved = previous is None or (values[key] < previous['value'] if key == 'loss'
                                           else values[key] > previous['value'])
            if improved:
                best[key] = {'epoch': epoch, 'value': values[key], 'validation': dict(values)}
                torch.save(self.model.state_dict(), os.path.join(directory, 'best_val_{}.pth'.format(key)))
        self._checkpoint_average_best = best
        with open(os.path.join(directory, 'selection.json'), 'w', encoding='utf-8') as file_obj:
            json.dump({'best': best, 'selectors': selectors}, file_obj, indent=2)

    def _load_averaged_candidates(self):
        selectors = self._average_selectors()
        if not selectors:
            return
        directory = os.path.join(self.args.log_dir, 'average_candidates')
        state, sources = average_checkpoints(
            directory, {'best': self._checkpoint_average_best}, selectors, self.device)
        self.model.load_state_dict(state, strict=True)
        checkpoint = os.path.join(self.args.log_dir, 'best_averaged_model.pth.m')
        torch.save(self.model.state_dict(), checkpoint)
        self.logger.info('Testing single model with averaged parameters from epochs {}: {}'.format(
            [source['epoch'] for source in sources], checkpoint))

    def train_epoch(self, epoch):
        self.model.train()
        if hasattr(self.model, 'set_epoch'):
            self.model.set_epoch(epoch)
        train_loss = 0
        train_classification_loss = 0
        train_physics_loss = 0
        train_auxiliary_loss = 0
        diagnostic_sums = defaultdict(float)
        diagnostic_counts = defaultdict(int)
        train_args = getattr(self, 'args', getattr(self.model, 'args', None))
        class_weights = getattr(train_args, 'class_weights', None)
        for batch_idx, data in enumerate(self.train_loader):
            self.optimizer.zero_grad(set_to_none=True)
            data = self._move_to_device(data)
            out_labels, U, S, D = self.model(data)
            
            p_loss = self.model.physics_loss(U, S, D, data.user_state)

            if getattr(train_args, 'base_model', None) == 'DIGNN' and class_weights is not None:
                classification_loss = F.nll_loss(
                    out_labels, data.y.reshape(-1).long(),
                    weight=out_labels.new_tensor(class_weights),
                )
            elif hasattr(self.model, 'classification_loss'):
                classification_loss = self.model.classification_loss(
                    out_labels,
                    data.y,
                )
            else:
                classification_loss = F.nll_loss(out_labels, data.y)
            loss = classification_loss + p_loss
            aux_loss_value = 0.0
            if hasattr(self.model, 'auxiliary_loss'):
                aux_loss = self.model.auxiliary_loss()
                if aux_loss is not None:
                    loss = loss + aux_loss
                    aux_loss_value = aux_loss.item()
            loss.backward()
            train_loss += loss.item()
            train_classification_loss += classification_loss.item()
            train_physics_loss += p_loss.item()
            train_auxiliary_loss += aux_loss_value
            self._accumulate_diagnostics(diagnostic_sums, diagnostic_counts)
            self.optimizer.step()

        if hasattr(self.model, 'refresh_training_bank'):
            self.model.refresh_training_bank(self.train_loader)

        train_epoch_loss = train_loss/self.train_per_epoch
        train_metrics = {
            'train_loss': train_epoch_loss,
            'train_classification_loss': (
                train_classification_loss / self.train_per_epoch
            ),
            'train_physics_loss': train_physics_loss / self.train_per_epoch,
            'train_auxiliary_loss': train_auxiliary_loss / self.train_per_epoch,
        }
        train_diagnostics = self._average_diagnostics(
            diagnostic_sums,
            diagnostic_counts,
        )
        self._write_train_tensorboard(epoch, train_metrics, train_diagnostics)

        self.logger.info('*******Traininig Epoch {}: averaged Loss : {:.6f}'.format(epoch, train_epoch_loss))

        return train_epoch_loss

    def validate_epoch(self, epoch):

        val_losses = []
        y_true = []
        y_pred = []
        y_score = []
        diagnostic_sums = defaultdict(float)
        diagnostic_counts = defaultdict(int)
        self.model.eval()
        with torch.no_grad():
            for batch_idx, data in enumerate(self.val_loader):
                data = self._move_to_device(data)
                val_out, _, _, _ = self.model(data)
                if hasattr(self.model, 'classification_loss'):
                    val_loss = self.model.classification_loss(
                        val_out,
                        data.y,
                    )
                else:
                    val_loss = F.nll_loss(val_out, data.y)
                val_losses.append(val_loss.item())
                y_true += data.y.tolist()
                y_pred += val_out.max(1).indices.tolist()
                y_score += val_out.softmax(dim=-1)[:, 1].tolist()
                self._accumulate_diagnostics(diagnostic_sums, diagnostic_counts)

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        val_loss = np.mean(val_losses)
        val_acc = accuracy_score(y_true, y_pred)
        try:
            val_auc = roc_auc_score(y_true, y_pred)
        except ValueError:
            val_auc = np.nan
        val_f1 = f1_score(y_true, y_pred, zero_division=0)
        val_metrics = {
            'val_loss': val_loss,
            'val_acc': val_acc,
            'val_auc': val_auc,
            'val_f1': val_f1,
        }
        self.logger.info(
            '*******Val Epoch {}: Loss {:.6f} | Acc {:.4f} | AUC {:.4f} | F1 {:.4f}'.format(
                epoch, val_loss, val_acc, val_auc, val_f1
            )
        )
        val_diagnostics = self._average_diagnostics(
            diagnostic_sums,
            diagnostic_counts,
        )
        self._write_val_tensorboard(epoch, val_metrics, val_diagnostics)
        
        return val_metrics
    
    def test(self):
        # test
        y_true = []
        y_pred = []
        y_score = []
        reliable_diagnostics = getattr(self.model, 'reliable_fusion', None) is not None
        diagnostic_sums, diagnostic_counts = defaultdict(float), defaultdict(int)
        self.model.eval()
        with torch.no_grad():
            for batch_idx, data in enumerate(self.test_loader):
                data = self._move_to_device(data)
                test_out, _, _, _ = self.model(data)
                if reliable_diagnostics:
                    self.model.record_reliability_targets(test_out, data.y)
                    self._accumulate_diagnostics(diagnostic_sums, diagnostic_counts)

                y_true += data.y.tolist()
                y_pred += test_out.max(1).indices.tolist()
                y_score += test_out.softmax(dim=-1)[:, 1].tolist()

            y_true = np.array(y_true)
            y_pred = np.array(y_pred)

            acc = accuracy_score(y_true, y_pred)
            auc = roc_auc_score(y_true, y_pred) if len(np.unique(y_true)) > 1 else np.nan
            f1 = f1_score(y_true, y_pred, zero_division=0)

            metrics = {'acc': acc, 'auc': auc, 'f1': f1}
            metrics['macro_f1'] = f1_score(y_true, y_pred, labels=[0, 1], average='macro', zero_division=0)
            class_f1 = f1_score(y_true, y_pred, labels=[0, 1], average=None, zero_division=0)
            metrics.update(f1_class0=float(class_f1[0]), f1_class1=float(class_f1[1]))
            if reliable_diagnostics:
                reliability = self._average_diagnostics(diagnostic_sums, diagnostic_counts)
                metrics.update(reliability)
                self.logger.info('Topology reliability diagnostics: {}'.format(reliability))
            self.logger.info("Test Acc: {:.4f} | AUC: {:.4f} | F1 {:.4f}".format(acc, auc, f1))
            self._write_test_tensorboard(metrics)
            return metrics

    def load_evaluation_checkpoint(self):
        checkpoint_path = getattr(self.args, 'checkpoint_path', None)
        if checkpoint_path is None or not str(checkpoint_path).strip():
            raise ValueError('--checkpoint_path is required with --eval_only')
        checkpoint_path = os.path.abspath(
            os.path.expanduser(str(checkpoint_path).strip())
        )
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(
                'Evaluation checkpoint not found: {}'.format(checkpoint_path)
            )

        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        if isinstance(checkpoint, dict):
            for key in ('state_dict', 'model_state_dict', 'model'):
                nested = checkpoint.get(key)
                if isinstance(nested, dict):
                    checkpoint = nested
                    break
        if not isinstance(checkpoint, dict):
            raise TypeError(
                'Checkpoint must be a state_dict or contain state_dict/model_state_dict; '
                'got {}'.format(type(checkpoint).__name__)
            )

        self.model.load_state_dict(checkpoint, strict=True)
        self.logger.info(
            'Loaded evaluation checkpoint: {}'.format(checkpoint_path)
        )
  
        
    def train_process(self):

        try:
            if self._as_bool(getattr(self.args, 'eval_only', False)):
                self.load_evaluation_checkpoint()
                return self.test()

            start_time = time.time()

            selection_metric = self.get_selection_metric()
            selection_mode = SELECTION_METRIC_MODES[selection_metric]
            self.logger.info(
                'Checkpoint selection metric: {} ({})'.format(
                    selection_metric, selection_mode
                )
            )
            early_stopping = EarlyStopping(
                patience=self.args.patience,
                verbose=True,
                mode=selection_mode,
                metric_name=selection_metric,
            )

            for epoch in range(self.args.n_epochs):
                
                train_epoch_loss = self.train_epoch(epoch)
                
                if train_epoch_loss > 1e6:
                    self.logger.warning('Gradient explosion detected. Ending...')
                    break

                # validation
                val_metrics = self.validate_epoch(epoch)
                self._record_average_candidates(val_metrics, epoch)
                
                early_stopping(val_metrics[selection_metric], self.model, epoch, self.best_path)
                self._tb_add_scalar(
                    'selection/current_{}'.format(selection_metric),
                    val_metrics[selection_metric],
                    epoch,
                )
                self._tb_add_scalar(
                    'selection/best_{}'.format(selection_metric),
                    early_stopping.best_value,
                    epoch,
                )
                self._last_completed_epoch = epoch
                
                if early_stopping.early_stop:
                    self.logger.info("Validation performance didn\'t improve for {} epochs. "
                                    "Training stops.".format(self.args.patience))
                    break
            
            training_time = time.time() - start_time
            self.logger.info("== Training finished.\n"
                        "Total training time: {:.2f} min\t"
                        "best {}: {:.4f}\t"
                        "best epoch: {}\t".format(
                            (training_time / 60), 
                            selection_metric,
                            early_stopping.best_value,
                            early_stopping.best_epoch))

            best_model_path = self.best_path + '.m'
            if os.path.exists(best_model_path):
                self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))
                self.logger.info("Loaded best checkpoint for testing: {}".format(best_model_path))

            self._load_averaged_candidates()

            return self.test()
        finally:
            self.close_tensorboard()
