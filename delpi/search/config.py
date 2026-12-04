from typing import Union, List
from pathlib import Path


from pymsio import MassSpecFileReader
from delpi.chem.modification_param import ModificationParam
from delpi.search.result_manager import ResultManager
from delpi.database.decoy_generator import DecoyGenerator
from delpi.utils.yaml_file import load_yaml, save_yaml, resolve_input_files
from delpi.constants import DEFAULT_NCE, DEFAULT_Q_VALUE_CUTOFF, MIN_SEARCH_FRAGMENTS
from delpi.search.tda.protein_scoring import (
    DEFAULT_PROTEIN_SCORING,
    ProteinScoringMethod,
    validate_protein_scoring,
)

DEFAULT_DECOY_METHOD = "mutation"
# fragment.* keys applied at search time, not part of the library build.
SEARCH_ONLY_FRAGMENT_KEYS = ("min_fragments",)
SUPPORTED_FILE_TYPES =(".raw", ".mzml", ".mzml.gz", "h5")


class SearchConfig:

    def __init__(self, yaml_path: Union[Path, str]):
        self.yaml_path = Path(yaml_path)
        self.config = load_yaml(self.yaml_path)
        self.input_files = self._get_input_files()

    def _get_input_files(self):

        if "input_files" not in self.config:
            raise ValueError("Missing 'input_files' in configuration")

        return resolve_input_files(self.config["input_files"], SUPPORTED_FILE_TYPES)

    def __getitem__(self, key):
        return self.config[key]

    def save(self, yaml_path: Union[Path, str]):
        save_yaml(yaml_path, self.config)

    @property
    def q_value_cutoff(self):
        return self.config.get("q_value_cutoff", DEFAULT_Q_VALUE_CUTOFF)

    @property
    def protein_scoring(self) -> ProteinScoringMethod:
        """Scoring method shared by the protein picker and protein-group FDR."""
        return self.config.get("protein_scoring", DEFAULT_PROTEIN_SCORING)

    @property
    def acquisition_method(self) -> str:
        """Acquisition method for this search: 'DDA' or 'DIA' (default 'DIA')."""
        return self.config.get("acquisition_method", "DIA").upper()

    @property
    def db_dir(self):
        return Path(self.config["database_directory"])

    @property
    def output_dir(self):
        return Path(self.config["output_directory"])

    @property
    def refined_db_dir(self):
        return self.output_dir / "refined_speclib"

    @property
    def tl_ms2_h5_path(self):
        """Shared HDF5 of MS2/RT transfer-learning data for all runs.

        Written by :class:`~delpi.search.tl.data_prep.TransferLearningDataPreparator`.
        """
        return self.output_dir / "transfer_learning_ms2.h5"

    @property
    def log_file_path(self):
        return self.output_dir / "delpi.log"

    @property
    def fasta_file(self):
        return Path(self.config["fasta_file"])

    @property
    def run_names(self) -> List[str]:
        return [
            MassSpecFileReader.extract_run_name(input_file)
            for input_file in self.input_files
        ]

    def get_result_manager(self, run_name_or_index: Union[int, str]) -> ResultManager:

        if isinstance(run_name_or_index, int):
            input_file = self.input_files[run_name_or_index]
            run_name = MassSpecFileReader.extract_run_name(input_file)
        elif isinstance(run_name_or_index, str):
            run_name = run_name_or_index
        else:
            raise ValueError("run_name_or_index must be int or str")

        return ResultManager(run_name=run_name, output_dir=self.output_dir)

    def check_params(self) -> None:
        """Validate the configuration and create the output directory.

        Raises:
            ValueError: a required parameter is missing or invalid.
            FileNotFoundError: an input file does not exist.
        """
        if "input_files" not in self.config:
            raise ValueError(
                "Missing required parameter 'input_files' in configuration"
            )

        required_fields = ["output_directory", "database_directory"]
        for field in required_fields:
            if field not in self.config:
                raise ValueError(
                    f"Missing required parameter '{field}' in configuration"
                )

        validate_protein_scoring(self.protein_scoring)
        _ = self.min_search_fragments  # validate early
        _ = self.nce
        scoring_model_path = self.scoring_model_path
        if scoring_model_path is not None and not scoring_model_path.is_file():
            raise FileNotFoundError(f"Scoring model not found: {scoring_model_path}")

        self.output_dir.mkdir(parents=True, exist_ok=True)

        q_value_cutoff = self.config.get("q_value_cutoff", 0.01)
        if not 0 <= q_value_cutoff <= 1:
            raise ValueError(
                f"q_value_cutoff must be between 0 and 1, got {q_value_cutoff}"
            )

        decoy_method = self.decoy_method
        if decoy_method not in DecoyGenerator.supported_methods:
            raise ValueError(
                f"Unsupported decoy method '{decoy_method}'. "
                f"Supported methods: {DecoyGenerator.supported_methods}"
            )

        if len(self.input_files) < 1:
            raise ValueError("No input files specified.")

        for input_file in self.input_files:
            if not input_file.exists():
                raise FileNotFoundError(f"Input file not found: {input_file}")

    def get_db_params(self) -> dict:
        """Return the config entries that define the library build."""
        db_params = {}

        db_param_keys = [
            "fasta_file",
            "digest",
            "modification",
            "precursor",
            "fragment",
            "decoy_method",
        ]

        for key in db_param_keys:
            if key in self.config:
                db_params[key] = self.config[key]

        # Search-time options inside DB sections do not affect the library.
        if isinstance(db_params.get("fragment"), dict):
            db_params["fragment"] = {
                k: v
                for k, v in db_params["fragment"].items()
                if k not in SEARCH_ONLY_FRAGMENT_KEYS
            }
            db_params["fragment"]["nce"] = self.nce  # compare the value built

        if "decoy_method" in db_params:
            # Compare the method that is actually built (null -> default).
            db_params["decoy_method"] = self.decoy_method

        return db_params

    @property
    def decoy_method(self) -> str:
        """Decoy generation method from ``decoy_method`` (default: mutation)."""
        return self.config.get("decoy_method") or DEFAULT_DECOY_METHOD

    @property
    def min_search_fragments(self) -> int:
        """Minimum stored library fragments for a precursor to be searched.

        Set by ``fragment.min_fragments`` (default ``MIN_SEARCH_FRAGMENTS``);
        must be an integer >= 3. ``fragment.max_fragments`` is the library's
        upper bound. Unlike the other ``fragment`` keys, it is applied at
        search time and excluded from the saved-library parameter check.
        """
        fragment = self.config.get("fragment") or {}
        value = fragment.get("min_fragments")
        if value is None:  # absent or left empty in YAML
            value = MIN_SEARCH_FRAGMENTS
        if isinstance(value, bool) or not isinstance(value, int) or value < 3:
            raise ValueError(
                f"fragment.min_fragments must be an integer >= 3, got {value!r}"
            )
        return value

    @property
    def nce(self) -> float:
        """MS2 predictor NCE for the library (``fragment.nce``, default 30)."""
        fragment = self.config.get("fragment") or {}
        value = fragment.get("nce")
        if value is None:  # absent or left empty in YAML
            return DEFAULT_NCE
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise ValueError(f"fragment.nce must be a positive number, got {value!r}")
        return value

    @property
    def scoring_model_path(self) -> Path | None:
        """Scoring model (encoder + classifier head) used instead of the
        bundled delpi.unified.pth, from ``scoring_model_path``.

        An exported .pth or a Lightning training checkpoint (.ckpt), loaded
        without export; an internal option for ablation tests. None (default)
        uses the bundled model.
        """
        value = self.config.get("scoring_model_path")
        return None if value is None else Path(value)

    @property
    def enable_mbr(self) -> bool:
        """Whether to run the two-pass, MBR-guided search.

        ``enable_mbr`` defaults to on for DIA and off for DDA. Always off for
        a single run, since the two-pass design needs cross-run global scoring.
        """
        if len(self.input_files) <= 1:
            return False
        default = self.acquisition_method == "DIA"
        return bool(self.config.get("enable_mbr", default))

    @property
    def is_phospho_search(self) -> bool:
        mod_params = self.config.get("modification", {}).get("mod_param_set", []) or []
        for mod in mod_params:
            if mod.get("mod_name", "").lower() == "phospho":
                return True
        return False

    def _compare_mod_params(self, mod_params1: list, mod_params2: list) -> bool:
        """True if both ``mod_param_set`` lists hold the same mods, in any order."""
        # yaml `null` (e.g. mod_param_set: null) loads as None, not []
        mod_params1 = mod_params1 or []
        mod_params2 = mod_params2 or []

        if len(mod_params1) != len(mod_params2):
            return False

        encoded1 = sorted([ModificationParam(**mods).encode() for mods in mod_params1])
        encoded2 = sorted([ModificationParam(**mods).encode() for mods in mod_params2])

        return encoded1 == encoded2

    def _find_diff_keys(self, d1: dict, d2: dict, prefix: str = "") -> List[str]:
        """Return dotted paths of keys whose values differ, recursing into
        dicts and lists. Keys missing from either dict are ignored.
        """
        diffs = []
        all_keys = set(d1.keys()) & set(d2.keys())

        for key in all_keys:
            v1 = d1.get(key)
            v2 = d2.get(key)
            path = f"{prefix}.{key}" if prefix else key

            if key == "mod_param_set":
                if not self._compare_mod_params(v1, v2):
                    diffs.append(path)
            elif isinstance(v1, dict) and isinstance(v2, dict):
                diffs.extend(self._find_diff_keys(v1, v2, path))
            elif isinstance(v1, list) and isinstance(v2, list):
                min_len = min(len(v1), len(v2))
                for i in range(min_len):
                    if isinstance(v1[i], dict) and isinstance(v2[i], dict):
                        diffs.extend(self._find_diff_keys(v1[i], v2[i], f"{path}[{i}]"))
                    elif v1[i] != v2[i]:
                        diffs.append(f"{path}[{i}]")
                if len(v1) != len(v2):
                    diffs.append(path + f" (length mismatch)")
            elif v1 != v2:
                diffs.append(path)

        return diffs

    def compare_with_saved_params(self, db_dir: Path) -> List[str]:
        """Return the DB parameter keys that differ from ``db_dir/param.yaml``."""
        param_file = db_dir / "param.yaml"

        saved_params = load_yaml(param_file)
        # Libraries built before the key rename store the method as "decoy".
        if "decoy" in saved_params and "decoy_method" not in saved_params:
            saved_params["decoy_method"] = saved_params.pop("decoy")
        # Libraries built before fragment.nce existed used DEFAULT_NCE.
        if isinstance(saved_params.get("fragment"), dict):
            saved_params["fragment"].setdefault("nce", DEFAULT_NCE)
        current_params = self.get_db_params()

        return self._find_diff_keys(saved_params, current_params)

    def check_database_exists(self) -> bool:
        """Return True if ``db_dir`` holds a library built with these parameters.

        Returns False if ``db_dir`` or its ``param.yaml`` is missing.

        Raises:
            ValueError: the saved library parameters differ from the config.
        """
        if not self.db_dir.exists():
            return False

        param_file = self.db_dir / "param.yaml"
        if not param_file.exists():
            return False

        db_params = self.get_db_params()
        if len(db_params) == 0:
            return True
            # warnings.warn(
            #     f"Database files already exist, but parameters used for DB generation are different with current params: {diff_keys}. "
            #     "These parameters will be ignored and the existing database will be used. "
            # )

        diff_keys = self.compare_with_saved_params(self.db_dir)
        if len(diff_keys) > 0:
            raise ValueError(
                f"Database files already exist, but parameters used for DB generation are different with current params: {diff_keys}"
            )

        return True
