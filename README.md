# DelPi

DelPi is an open-source (MIT) search engine that identifies peptides in DIA and DDA mass spectrometry data. For each candidate peptide, DelPi pairs the expected precursor and fragment peaks with the peaks observed across neighboring scans, and a Transformer encoder scores this Peptide–Multi-Spectra Match (PmSM).

## Key features

- **Representation learning:** The encoder learned to score candidates directly from spectral peaks, without handcrafted features.
- **One encoder for DIA and DDA:** The same trained encoder searches both acquisition modes, with no fine-tuning for new datasets.
- **Sensitive and fast:** In our DIA and DDA benchmarks, DelPi identified more precursors and peptides at 1% FDR than state-of-the-art search engines in nearly every comparison. On a single consumer-grade GPU (RTX 4090), it searches a 25-min-gradient DIA run (human sample, Orbitrap Astral) in about 10 min and a CPTAC DDA run in under 2 min.
- **Library-free and easy to run:** DelPi builds an in silico spectral library from a FASTA file, supports common UniMod modifications, and runs from a Windows GUI or the command line.

## Requirements

- **GPU:** NVIDIA GPU with CUDA. CPU-only execution and macOS (including Apple Silicon) are not supported.
- **OS:** Linux or Windows.
- **Memory:** at least 32 GB RAM. DelPi processes one run at a time, so plan for the size of the largest run file plus about 16 GB.
- **Data:** DIA or DDA runs in Thermo RAW or mzML (`.mzML`, `.mzML.gz`) format. Convert other vendor formats to mzML with [ProteoWizard MSConvert](https://proteowizard.sourceforge.io). Ion mobility data (FAIMS, PASEF) are not yet supported.

## Installation

DelPi is available as a Windows GUI application and as a command-line tool for Linux and Windows. Expand the one you need.

<details>
<summary><b>Windows GUI application</b>: installer with all dependencies</summary>

<br>

Download the latest Windows installer (`.exe`) from the [Releases page](https://github.com/bertis-informatics/delpi/releases) and run it. No further setup is needed, and searches are configured in the GUI instead of a YAML file.

<p align="center">
   <img src="examples/images/gui_screenshot.jpg" width="512" alt="DelPi Windows GUI application">
</p>

</details>

<details>
<summary><b>Command-line tool</b>: install from source (Linux and Windows)</summary>

<br>

1. Clone the repository.
   ```bash
   git clone https://github.com/bertis-informatics/delpi.git
   cd delpi
   ```

2. Create and activate a Python 3.12 environment with [uv](https://github.com/astral-sh/uv) or conda.
   ```bash
   # uv (--seed installs pip, which the pymsio install script uses)
   uv venv delpi_env --python 3.12 --seed
   source delpi_env/bin/activate        # Windows: delpi_env\Scripts\activate

   # or conda
   conda create -n delpi_env python=3.12 -y
   conda activate delpi_env
   ```

3. Install PyTorch with CUDA support, using the command for your system from the [PyTorch website](https://pytorch.org/get-started/locally/). For CUDA 12.8:
   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cu128
   ```

4. Install [pymsio](pymsio/README.md), the bundled reader for RAW and mzML files. The script asks you to accept the Thermo RawFileReader license, downloads its libraries and installs pymsio. On Windows, run it in PowerShell, not Command Prompt. On Linux, it also offers to install Mono, which reading RAW files requires.
   ```bash
   bash pymsio/install.sh         # Linux
   .\pymsio\install.ps1           # Windows PowerShell
   ```

5. Install DelPi and check that the command runs.
   ```bash
   pip install .
   delpi --help
   ```

</details>

## Quick start

This test searches six DIA runs from the [Skyline DIA tutorial](https://skyline.ms/tutorials/DIA-QE.zip) and takes a few minutes.

```bash
wget https://skyline.ms/tutorials/DIA-QE.zip
unzip DIA-QE.zip
```

Use the runs in `DIA-QE/DIA/*.mzML` as input files and `DIA-QE/DIA/target_protein_sequences.fasta` as the FASTA file.

- **Windows GUI:** select the input files, the FASTA file, an output folder and a spectral library folder, review the settings and click **Run**.
- **Command line:** copy the example configuration, set `input_files`, `fasta_file`, `output_directory` and `database_directory`, and run DelPi.
  ```bash
  cp data/example_param.yaml my_config.yaml
  delpi my_config.yaml
  ```

The results are written to the output folder (see [Output files](#output-files)). [examples/output](examples/output) contains the results of this test for comparison.

## Configuration

A search is defined in a YAML file. Start from [data/example_param.yaml](data/example_param.yaml), whose comments explain each setting.

| Setting | Description |
|---|---|
| `acquisition_method` | `DIA` (default) or `DDA` |
| `input_files` | A file path, a glob pattern or a list of them. Patterns may use `*`, `?`, `[]` and recursive `**`, e.g. `/data/*.mzML` or `/data/**/*.raw`. |
| `fasta_file` | Protein database used to build the spectral library |
| `output_directory` | Folder for the results. It must not already hold results for the same runs. |
| `database_directory` | Folder for the spectral library. A library built earlier with the same FASTA file and library settings is reused; if the settings differ, DelPi stops with an error, so use a new folder. |
| `output_format` | `parquet` (default) or `tsv` |
| `output_decoy` | Also write decoy matches (default `false`) |
| `q_value_cutoff` | q-value threshold for reported results and quantification (default `0.01`) |
| `enable_mbr` | Match-between-runs: a second search pass against a library of precursors identified in the first pass. Default `true` for DIA and `false` for DDA; always off for a single run. |
| `ms1_mass_tol_in_ppm`, `ms2_mass_tol_in_ppm` | Precursor and fragment mass tolerances (10 ppm in the example) |
| `protein_scoring` | Protein-group score used for protein inference and protein-group FDR: `top_two_combined` (default; sum of the two best peptide scores) or `best_peptide_per_protein` |
| `grouping_type` | `parsimonious_grouping` (default; proteins with the same identified peptides form one group) or `lead_only` (one protein per group) |
| `decoy_method` | `mutation` (default), `pseudo_reverse`, `pseudo_shuffle` or `swap` |
| `digest`, `modification`, `precursor`, `fragment` | Library settings: enzyme (`trypsin`, `lys-c`, `glu-c`, `asp-n` or `chymotrypsin`), peptide length, missed cleavages, modifications, charge states, m/z ranges and the collision energy for fragment prediction (`fragment.nce`, default 30) |

Modifications are given by their [PSI-MS name](https://www.unimod.org/fields.html) (e.g. `Oxidation`) or UniMod accession (e.g. `UniMod:35`).

Command-line options:

```bash
delpi my_config.yaml [--device cuda:1] [--batch-size auto] [--log-level info]
```

- `--device`: GPU to use (default `cuda`)
- `--batch-size`: inference batch size; `auto` (default) sets it from GPU memory
- `--log-level`: `debug`, `info` (default), `warning` or `error`

## Output files

DelPi writes these files to `output_directory`, as Parquet or TSV depending on `output_format`:

| File | Contents |
|---|---|
| `pmsm_results.<parquet\|tsv>` | Identified precursors, one row per precursor and run, with q-values and quantities |
| `protein_group_maxlfq_results.<parquet\|tsv>` | DIA only: protein-group abundances per run, calculated by MaxLFQ |
| `pmsm_results.first.<parquet\|tsv>` | MBR only: results of the first search pass |
| `delpi.log` | Search log, including the configuration and identification counts |
| `<run>.delpi.h5`, `<run>_rt_calib_1.jpg`, `refined_speclib/`, `lightning_logs/` | Intermediate files: per-run search data, retention-time calibration plots, the MBR library and rescoring training logs |

### Filtering `pmsm_results`

A row is reported if it passes `q_value_cutoff` at the run level (`precursor_q_value`) or the experiment level. The experiment-level column is `library_precursor_q_value` with MBR and `global_precursor_q_value` without MBR.

- **Precursors identified in a run:** filter on both the run-level and experiment-level q-values. DelPi quantifies these precursors.
- **Precursors identified in the experiment:** filter on the experiment-level q-value alone.
- If `output_decoy: true`, also remove rows with `is_decoy = true`.

Peptide-level q-values refer to modified sequences regardless of charge state. Protein-group q-values follow the same pattern (`protein_group_q_value`, and `library_` or `global_protein_group_q_value`).

<details>
<summary>Columns of <code>pmsm_results</code></summary>

<br>

| Column | Description |
|---|---|
| **Identification** | |
| `run_name` | Name of the LC–MS run |
| `modified_sequence` | Peptide sequence with modifications as UniMod accessions, e.g. `_C(UniMod:4)HGEGVQVNR.` |
| `peptide` | Unmodified peptide sequence |
| `precursor_charge` | Precursor charge state |
| `sequence_length` | Peptide length |
| `is_decoy` | Whether the match comes from a decoy peptide |
| `protein_group` | Protein group inferred from the identified peptides (FASTA IDs separated by `;`) |
| `master_protein` | Lead protein of the group |
| `fasta_id` | All proteins that contain the peptide (FASTA IDs separated by `;`) |
| **Scores and q-values** | |
| `score` | Final PmSM score, after dataset-level rescoring |
| `logit` | PmSM score from the DelPi encoder, before rescoring |
| `precursor_q_value`, `peptide_q_value`, `protein_group_q_value` | Run-level q-values |
| `library_precursor_q_value`, `library_peptide_q_value`, `library_protein_group_q_value` | MBR only: experiment-level q-values from the first pass, used to filter the results |
| `global_precursor_q_value`, `global_peptide_q_value`, `global_protein_group_q_value` | Experiment-level q-values across all runs. With MBR, these come from the second pass and are diagnostic only. |
| `protein_group_score`, `global_protein_group_score` | Run-level and experiment-level protein-group scores used for protein-group FDR |
| **Retention time** | |
| `frame_num` | Scan number at the center of the PmSM |
| `observed_rt` | Observed retention time (s) |
| `predicted_rt` | Predicted retention time, calibrated to the run (s) |
| **Quantification** (filled only for target precursors identified in the run) | |
| `ms1_quantity` | Precursor peak area integrated from MS1 spectra |
| `ms2_quantity` | DIA only: precursor abundance from fragment signals |
| `ms2_quantity_normalized` | DIA only: `ms2_quantity` after retention time-dependent normalization across runs; the input to MaxLFQ |
| `normalization_factor`, `global_log2_shift`, `local_log2_shift` | DIA only: normalization applied to `ms2_quantity` |
| **Internal** | |
| `run_index`, `pmsm_index`, `precursor_index`, `peptide_index`, `peptidoform_index`, `protein_index`, `mod_ids`, `mod_sites`, `cluster`, `median_intensity`, `n_accepted_spectra` (DDA only) | Indices and values used during the search |

</details>

<details>
<summary>Columns of <code>protein_group_maxlfq_results</code> (DIA only)</summary>

<br>

| Column | Description |
|---|---|
| `protein_group` | Protein group (FASTA IDs separated by `;`) |
| `run_index`, `run_name` | LC–MS run |
| `abundance` | Protein-group abundance calculated by MaxLFQ (Cox et al., 2014) from `ms2_quantity_normalized`, for protein groups that pass `q_value_cutoff` |

</details>

## Citation

If you use DelPi in your research, please cite:

Park, J., Kim, K., Kang, U.-B., & Kim, S. *DelPi Learns Generalizable Peptide–Signal Correspondence for Mass Spectrometry-Based Proteomics.* bioRxiv (2026). https://doi.org/10.64898/2026.01.06.697814

## License

DelPi is available under the [MIT License](LICENSE.txt).

## Contact

For questions, bug reports or feature requests, please contact **Jungkap Park, Ph.D.** at jungkap.park@bertis.com.
