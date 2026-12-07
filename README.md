# AltereGO

AltereGO predicts Gene Ontology (GO) Molecular Function annotations by combining independently pretrained sequence- and structure-derived protein foundation models through score-level late fusion.

## Prediction modes

AltereGO automatically selects one of three validated inference modes according to the supplied inputs.

| Input | Models | Fusion weights | Default decision threshold |
|---|---|---|---:|
| Sequence | ESM2-3B, ProtT5, Ankh-Large | 0.43, 0.30, 0.27 | 0.50 |
| Structure | ProstT5-3Di | 1.00 | 0.52 |
| Sequence and structure | ESM2-3B, ProtT5, Ankh-Large, ProstT5-3Di | 0.40, 0.29, 0.25, 0.06 | 0.48 |

Sequence and structure arguments are individually optional, but at least one must be provided.

The initial release accepts one protein sequence and one single-chain structure per run. When both inputs are supplied, the user is responsible for ensuring that they represent the same protein.

## Exploratory prediction selection

The thresholds in the table maximize validation micro-F1 on GO-propagated
scores for the released seed-42 checkpoints. Fusion weights were selected
on raw validation micro-average precision. Validation and test scoring
excluded protein–GO pairs supported only by computational annotations,
including ancestors supported solely through those annotations. The predictor
returns scores for all 8,446 terms for a new query protein.

Use `--exploratory` to apply a fixed cutoff of 0.50. At the precision shown
above, this matches the sequence-only default, lowers the structure-only
cutoff, and raises the combined cutoff. The flag affects binary calls only.

### Sequence-only exploratory prediction

    alterego --sequence protein.fasta --output exploratory_sequence.tsv --exploratory

### Structure-only exploratory prediction

    alterego --structure protein.pdb --output exploratory_structure.tsv --exploratory

Foldseek must be on PATH or supplied through `--foldseek`.

### Combined exploratory prediction

    alterego --sequence protein.fasta --structure protein.pdb --output exploratory_combined.tsv --exploratory

### Batch exploratory prediction

    alterego-batch --sequence proteins.fasta --output exploratory_batch.tsv --device cuda --exploratory

The batch command supports sequence-only inference and loads each foundation
model once for all input records. Run `--device cuda` on a GPU-equipped node.

The full TSV retains all scores. Its `predicted` column and the selected
`_predicted.tsv` use the active decision threshold. JSON metadata records
`decision_threshold` and the Boolean `exploratory` flag. Batch NPZ files also
record the active threshold, binary predictions, and exploratory flag,
including with `--compact`. Compact mode skips TSV and JSON outputs.

Omit `--exploratory` to retain the validated default threshold. Use separate
output paths when retaining both default and exploratory results.

## Installation

### Clone with Git LFS

The trained residual MLP weights are stored using Git Large File Storage (Git LFS). Install and initialize Git LFS before cloning:

    git lfs install
    git clone <repository-url>
    cd AltereGO

Verify that the model files were downloaded rather than retained as Git LFS pointer files:

    git lfs pull
    ls -lh model/*.safetensors

### Validated GPU environment

The provided environment was validated with Python 3.10, PyTorch 2.11.0, CUDA 12.6, and the dependency versions specified in `environment.yml`.

Create and activate the environment:

    conda env create -f environment.yml
    conda activate alterego

The environment installs AltereGO in editable mode. The cloned repository must therefore remain available after installation because it contains the trained model weights and GO resources.

### Existing Python environment

AltereGO can also be installed into an existing compatible environment:

    pip install -e .

For GPU use, install the PyTorch build appropriate for the local CUDA environment before installing AltereGO.

## Foundation-model downloads

The original pretrained ESM2-3B, ProtT5, Ankh-Large, and ProstT5 checkpoints are not duplicated in this repository. They are obtained through their respective software packages and model repositories on first use.

The first inference run therefore requires internet access unless the foundation-model checkpoints are already present in the local model cache. These checkpoints require substantial disk space.

## Foldseek

Foldseek is required for structure-based prediction and must either be available on `PATH` or supplied using `--foldseek`.

The structural workflow was validated using Foldseek commit:

    8dc75c74ad0eddab73cfd905963d13bf74dc012b

## Sequence-only prediction

    alterego \
      --sequence protein.fasta \
      --output predictions.tsv

Sequence-only prediction generates ESM2-3B, ProtT5, and Ankh-Large embeddings and applies the validated three-way fusion configuration.

## Structure-only prediction

    alterego \
      --structure protein.pdb \
      --output predictions.tsv

The supplied structure is converted into Foldseek 3Di tokens and embedded using ProstT5.

If Foldseek is not available on `PATH`:

    alterego \
      --structure protein.pdb \
      --foldseek /path/to/foldseek \
      --output predictions.tsv

PDB and mmCIF structure files are supported. The initial release expects the structure file to produce one Foldseek 3Di record.

## Combined sequence and structure prediction

    alterego \
      --sequence protein.fasta \
      --structure protein.pdb \
      --output predictions.tsv

This mode applies the published four-way late-fusion configuration.

## Device selection

AltereGO automatically uses CUDA when an available GPU is detected and otherwise falls back to CPU.

A device can be selected explicitly:

    alterego \
      --sequence protein.fasta \
      --output predictions.tsv \
      --device cuda

or:

    alterego \
      --sequence protein.fasta \
      --output predictions.tsv \
      --device cpu

GPU inference is strongly recommended. The foundation models are loaded sequentially to reduce peak memory consumption.

CPU inference is supported but can be slow and memory-intensive, particularly for sequence-based prediction, which requires three large foundation models. Structure-only CPU inference is generally more manageable.

## Output

The output table contains all 8,446 Molecular Function GO terms ranked from highest to lowest prediction score.

Output columns include:

- `protein_id`: input protein identifier
- `go_id`: Gene Ontology identifier
- `name`: GO term name
- `definition`: GO term definition
- `score`: hierarchy-propagated prediction score
- `predicted`: whether the score meets the active threshold (the validated default or 0.50 with `--exploratory`)

A JSON metadata file is written alongside the prediction table and records:

- Protein identifier
- Prediction mode
- Decision threshold
- Whether exploratory selection was enabled
- Number of threshold-selected terms

The complete ranked output is retained because biologically informative candidate functions may rank highly even when they do not exceed the global binary decision threshold.

## Training-time embedding behavior

- ESM2-3B uses final-layer residue representations from the full cleaned sequence. An out-of-memory fallback encodes nonoverlapping chunks of up to 1,022 residues. Float32 residue sums are divided by the total cleaned sequence length.
- ProtT5 averages retained residue tokens, excluding special tokens and padding. At most 1,023 residues fit within its 1,024-token limit.
- Ankh-Large averages nonpadding tokens, including retained special tokens, with a 1,024-token limit.
- ProstT5 encodes the Foldseek 3Di string with the `<fold2AA>` prefix. Pooling averages up to 1,022 retained structural tokens and excludes the prefix, other special tokens, and padding.
- Each standalone head receives an L2-normalized protein embedding. The predictor combines raw sigmoid probabilities using the selected weights, propagates the fused scores to GO parents, then applies the mode's decision threshold.

## Model files

The release contains four trained residual MLP predictors in Safetensors format:

    model/esm2_mlp.safetensors
    model/prott5_mlp.safetensors
    model/ankh_mlp.safetensors
    model/prostt5_3di_mlp.safetensors

The accompanying `weights_manifest.json` provides SHA-256 checksums and model metadata.

## Reproduction testing

For validation protein `A0A023FFB5`, replaying the original 20-protein ESM2 batch reproduced the stored embedding exactly. When encoding the protein alone, the release and production extractors also agreed exactly with each other. The largest absolute difference between single-protein and benchmark ESM2 scores was 0.000765. All 8,446 binary GO calls matched the benchmark in each of the three input modes.

The validation fixture for `A0A023FFB5` contains four stored embeddings and independent seed-42 reference outputs. The test checks all four heads and compares all 8,446 propagated scores and binary calls in each public prediction mode.

Run:

    python3 tests/test_reproduction.py

The expected result is:

    Downstream reproduction test: PASS

## License

AltereGO is distributed under the MIT License. See `LICENSE` for details.

Because the software was developed in the context of funded research, institutional authorization should be confirmed before changing the repository from private to public.

## Citation

A manuscript citation will be added upon publication. Until then, please cite the AltereGO repository and associated manuscript preprint when available.

## Included example

AltereGO includes an example protein to verify correct installation and end-to-end sequence-and-structure inference.

### Example protein

**Q97TX9 — CRISPR-associated exonuclease Cas4**

- UniProt: [Q97TX9](https://www.uniprot.org/uniprotkb/Q97TX9/entry)
- Organism: *Saccharolobus solfataricus* strain P2
- Sequence length: 202 amino acids
- Protein status: UniProtKB reviewed (Swiss-Prot)
- Structure input: AlphaFold Protein Structure Database model `AF-Q97TX9-F1-model_v6`
- Reference study: Zhang J, Kasciukovic T, White MF. *The CRISPR associated protein Cas4 is a 5′ to 3′ DNA exonuclease with an iron-sulfur cluster.* PLOS ONE (2012). [https://doi.org/10.1371/journal.pone.0047232](https://doi.org/10.1371/journal.pone.0047232)

Cas4 is a single-stranded DNA exonuclease associated with CRISPR adaptation. It contains a nuclease domain and binds a [4Fe–4S] cluster.

### Example directory

    example/Q97TX9/

The directory contains:

    Q97TX9.fasta
    AF-Q97TX9-F1-model_v6.pdb
    example_summary.json
    expected_output/
    run_output/

### Run the example

From the AltereGO repository root:

    conda activate alterego
    pip install -e .

    alterego \
      --sequence example/Q97TX9/Q97TX9.fasta \
      --structure example/Q97TX9/AF-Q97TX9-F1-model_v6.pdb \
      --output example/Q97TX9/run_output/predictions.tsv

If Foldseek is not available on `PATH`:

    alterego \
      --sequence example/Q97TX9/Q97TX9.fasta \
      --structure example/Q97TX9/AF-Q97TX9-F1-model_v6.pdb \
      --foldseek /path/to/foldseek \
      --output example/Q97TX9/run_output/predictions.tsv

### Expected result

The default sequence-and-structure command ranks all 8,446 Molecular Function terms. The seed-42 release calls 25 terms for Q97TX9 at the validated four-way threshold of 0.48. The ranked scores, selected terms, and run metadata are in `expected_output/`. The output path in the reference metadata is relative to the repository root.

`example_summary.json` compares those calls with the revised benchmark annotations for Q97TX9 (25 positive terms and 2 terms excluded from evaluation). Predictions for masked terms remain in the output. The independent reference for the four classifier heads is described under **Reproduction testing**.

### Purpose of the example

This example verifies:

- FASTA parsing
- Foldseek 3Di conversion
- ESM2-3B, ProtT5, Ankh-Large, and ProstT5 embedding generation
- Loading of the four Safetensors residual MLP predictors
- GO hierarchy propagation
- Four-way score-level late fusion
- Ranked and thresholded Molecular Function output

## Batch sequence prediction

AltereGO supports sequence prediction from multi-record FASTA files through the `alterego-batch` command. Each FASTA identifier must be unique. The sequence foundation models are loaded once and reused across all records, avoiding repeated model-loading overhead.

```bash
alterego-batch \
  --sequence candidates.fasta \
  --output batch_predictions.tsv \
  --device cuda
```

The batch workflow applies the validated sequence-only fusion of ESM2-3B, ProtT5, and Ankh-Large. Records are processed sequentially within each foundation model to preserve the validated inference behavior and limit peak memory usage.

The command produces:

- `batch_predictions.tsv`: GO terms ranked by score for every protein.
- `batch_predictions_predicted.tsv`: terms meeting the active sequence-only decision threshold.
- `batch_predictions.npz`: complete score and binary-prediction matrices for all 8,446 GO terms.
- `batch_predictions.tsv.json`: metadata describing the run.

The human-readable TSV output can optionally be restricted to selected GO terms:

```bash
alterego-batch \
  --sequence candidates.fasta \
  --output selected_predictions.tsv \
  --go-terms GO:0004518 GO:0051539 \
  --device cuda
```

The NPZ archive retains the complete 8,446-term label space even when `--go-terms` is used. CPU batch inference is supported with `--device cpu`, although GPU inference is recommended for larger FASTA files.
