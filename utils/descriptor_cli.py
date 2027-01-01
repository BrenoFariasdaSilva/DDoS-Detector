"""Build dataset descriptor arguments without loading the analysis runtime."""

import argparse

from utils.oom_policy import add_oom_recovery_arguments


def parser(prog: str | None = None, *, help_enabled: bool = False) -> argparse.ArgumentParser:
    """Retain the worker's unknown-option behavior and add standard help only for discovery."""
    parser = argparse.ArgumentParser(prog=prog, add_help=help_enabled)
    parser.add_argument('--process-name', type=str, default=None)
    low_memory_group = parser.add_mutually_exclusive_group()
    low_memory_group.add_argument('--low-memory', dest='low_memory', action='store_true', default=None)
    low_memory_group.add_argument('--no-low-memory', dest='low_memory', action='store_false', default=None)
    parser.add_argument(
        '--include_preprocessing_metrics', dest='include_preprocessing_metrics', action='store_true', default=None
    )
    parser.add_argument(
        '--no-include_preprocessing_metrics', dest='include_preprocessing_metrics', action='store_false', default=None
    )
    parser.add_argument(
        '--include_data_augmentation_info', dest='include_data_augmentation_info', action='store_true', default=None
    )
    parser.add_argument(
        '--no-include_data_augmentation_info', dest='include_data_augmentation_info', action='store_false', default=None
    )
    parser.add_argument('--generate_table_image', dest='generate_table_image', action='store_true', default=None)
    parser.add_argument('--no-generate_table_image', dest='generate_table_image', action='store_false', default=None)
    parser.add_argument('--table_image_format', dest='table_image_format', default=None)
    parser.add_argument('--csv_output_suffix', dest='csv_output_suffix', default=None)
    parser.add_argument('--class_column_name', dest='class_column_name', default=None)
    parser.add_argument('--dropna_before_analysis', dest='dropna_before_analysis', action='store_true', default=None)
    parser.add_argument(
        '--no-dropna_before_analysis', dest='dropna_before_analysis', action='store_false', default=None
    )
    parser.add_argument(
        '--compute_class_distribution', dest='compute_class_distribution', action='store_true', default=None
    )
    parser.add_argument(
        '--no-compute_class_distribution', dest='compute_class_distribution', action='store_false', default=None
    )
    parser.add_argument(
        '--compute_feature_statistics', dest='compute_feature_statistics', action='store_true', default=None
    )
    parser.add_argument(
        '--no-compute_feature_statistics', dest='compute_feature_statistics', action='store_false', default=None
    )
    parser.add_argument('--round_decimals', dest='round_decimals', type=int, default=None)
    parser.add_argument('--batch_threshold_gb', dest='batch_threshold_gb', type=float, default=None)
    parser.add_argument('--config', dest='config', default='config.yaml')
    parser.add_argument('--descriptor-memory-mb', type=int, help='Descriptor workspace budget in MiB (default 24576)')
    parser.add_argument(
        '--tsne-drop-empty-columns',
        action='store_true',
        default=None,
        help='When no rows survive, retry projections without entirely missing non-target columns',
    )
    parser.add_argument('--retry-skipped', action='store_true', default=None, help='Recheck skipped t-SNE samples')
    parser.add_argument('--dataset-tsne', action='store_true', default=None, help='Pool files by dataset for t-SNE')
    parser.add_argument('--no-dataset-tsne', dest='dataset_tsne', action='store_false', default=None)
    parser.add_argument(
        '--tsne-variability-percent',
        type=float,
        help='Minimum per-class variance agreement in percent (0, 100], default 95',
    )
    parser.add_argument('--tsne-max-samples', type=int, help='Maximum rows per embedding (default 2000000)')
    parser.add_argument('--tsne-max-iter', type=int, help='Maximum iterations per embedding (minimum 251)')
    parser.add_argument('--tsne-jobs', type=int, help='Worker count for t-SNE (default 1)')
    parser.add_argument('--tsne-heartbeat-seconds', type=int, help='Stage heartbeat interval (default 60 seconds)')
    add_oom_recovery_arguments(parser)
    return parser
