from pathlib import Path
from tempfile import TemporaryDirectory

from test_smoke import (
    test_masked_pretraining_shapes,
    test_parameter_count_and_linear_probe,
    test_robustness_transforms_and_calibration,
    test_tokenizer_and_bssm_backward,
)
from test_splits_and_statistics import (
    test_cross_dataset_holds_out_entire_dataset,
    test_default_dataset_root_and_sd_si_estimand,
    test_manifest_paths_resolve_from_dataset_root,
    test_si_and_loso_are_subject_disjoint,
    test_statistics_use_paired_subjects,
)


def main() -> None:
    test_tokenizer_and_bssm_backward()
    test_masked_pretraining_shapes()
    test_parameter_count_and_linear_probe()
    test_robustness_transforms_and_calibration()
    test_si_and_loso_are_subject_disjoint()
    test_cross_dataset_holds_out_entire_dataset()
    test_default_dataset_root_and_sd_si_estimand()
    with TemporaryDirectory() as directory:
        root = Path(directory)
        test_statistics_use_paired_subjects(root)
        test_manifest_paths_resolve_from_dataset_root(root)
    print("9 dependency-free checks passed")


if __name__ == "__main__":
    main()
