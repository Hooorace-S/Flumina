from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RegionDefinition:
    """
    Binary evaluation region formed by a union of class labels.

    Args:
        name (str): Region name used in metric records and CSV columns.
        labels (tuple[int, ...]): Categorical labels included in the region.
    """

    name: str
    labels: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class TaskDefinition:
    """
    Dataset labels, evaluation regions, and case-macro Dice policy.

    Args:
        dataset_name (str): Canonical dataset name.
        protocol_id (str): Evaluation protocol identifier used in run artifacts.
        protocol_status (str): Relationship to the source evaluation protocol.
        label_names (tuple[str, ...]): Categorical label names indexed by class ID, starting with background.
        regions (tuple[RegionDefinition, ...]): Binary regions in checkpoint-selection and CSV column order.
        metrics (tuple[str, ...]): Metric identifiers reported by legacy inference.
        aggregation (str): Reduction used across subject metrics.
        metric_scope (str): Evaluation unit recorded for each metric.
        lesion_matching_method (str): Matching policy reported for the task.
        selection_proxy_id (str): Checkpoint-selection policy recorded in CSV output.
    """

    dataset_name: str
    protocol_id: str
    protocol_status: str
    label_names: tuple[str, ...]
    regions: tuple[RegionDefinition, ...]
    metrics: tuple[str, ...] = ("dice",)
    aggregation: str = "case_macro"
    metric_scope: str = "subject"
    lesion_matching_method: str = "not_applicable"
    selection_proxy_id: str = "unimed.case_macro_mean_dice"

    @property
    def num_classes(self) -> int:
        """
        Returns:
            int: Number of segmentation classes, including background.
        """
        return len(self.label_names)

    @property
    def selection_regions(self) -> tuple[str, ...]:
        """
        Returns:
            tuple[str, ...]: Ordered region names used for checkpoint selection.
        """
        return tuple(region.name for region in self.regions)


_AMOS_LABEL_NAMES = (
    "background",
    "spleen",
    "right kidney",
    "left kidney",
    "gall bladder",
    "esophagus",
    "liver",
    "stomach",
    "aorta",
    "postcava",
    "pancreas",
    "right adrenal gland",
    "left adrenal gland",
    "duodenum",
    "bladder",
    "prostate/uterus",
)

_TASKS = {
    task.dataset_name: task
    for task in (
        TaskDefinition(
            dataset_name="BraTS-2025-GLI",
            protocol_id="brats-2025-gli-case-macro-dice",
            protocol_status="output_compatible_unverified_matching",
            label_names=(
                "background",
                "non-enhancing tumor core (NETC)",
                "surrounding non-enhancing FLAIR hyperintensity (SNFH)",
                "enhancing tumor (ET)",
                "resection cavity (RC)",
            ),
            regions=(
                RegionDefinition("WT", (1, 2, 3)),
                RegionDefinition("TC", (1, 3)),
                RegionDefinition("ET", (3,)),
                RegionDefinition("NETC", (1,)),
                RegionDefinition("SNFH", (2,)),
                RegionDefinition("RC", (4,)),
            ),
        ),
        TaskDefinition(
            dataset_name="AMOS-2022",
            protocol_id="amos-2022-case-macro-dice",
            protocol_status="official_source_derived",
            label_names=_AMOS_LABEL_NAMES,
            regions=tuple(
                RegionDefinition(name, (label,))
                for label, name in enumerate(_AMOS_LABEL_NAMES[1:], start=1)
            ),
        ),
        TaskDefinition(
            dataset_name="MAMA-MIA",
            protocol_id="mama-mia-local-case-macro-dice",
            protocol_status="internal_proxy",
            label_names=("background", "tumor"),
            regions=(RegionDefinition("Tumor", (1,)),),
        ),
        TaskDefinition(
            dataset_name="KiTS-2023",
            protocol_id="kits-2023-local-case-macro-dice",
            protocol_status="internal_proxy",
            label_names=("background", "kidney", "tumor", "cyst"),
            regions=(
                RegionDefinition("Kidney and Masses", (1, 2, 3)),
                RegionDefinition("Masses", (2, 3)),
                RegionDefinition("Tumor", (2,)),
            ),
        ),
        TaskDefinition(
            dataset_name="LiTS",
            protocol_id="lits-local-case-macro-dice",
            protocol_status="internal_proxy",
            label_names=("background", "liver", "tumor"),
            regions=(
                RegionDefinition("Liver", (1, 2)),
                RegionDefinition("Tumor", (2,)),
            ),
        ),
    )
}


def get_task(dataset_name: str) -> TaskDefinition:
    """
    Look up the evaluation policy for a canonical dataset name.

    Args:
        dataset_name (str): Dataset name resolved by the training or inference configuration.

    Returns:
        TaskDefinition: Registered labels, regions, and scoring policy.
    """
    return _TASKS[dataset_name]
