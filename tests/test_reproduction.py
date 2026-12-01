from pathlib import Path

import numpy as np

from alterego.model import load_residual_mlp, predict_probabilities
from alterego.pipeline import AltereGOPredictor

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "tests/data/A0A023FFB5_masked_seed42.npz"


def test_masked_reproduction():
    predictor = AltereGOPredictor(REPO, device="cpu")
    with np.load(FIXTURE, allow_pickle=False) as ref:
        assert ref["accession"].item() == "A0A023FFB5"
        np.testing.assert_array_equal(predictor.label_space, ref["go_ids"])
        embeddings = {}

        for key in ("esm2", "prott5", "ankh", "prostt5_3di"):
            cfg = predictor.config["models"][key]
            vector = ref["embedding_" + key]
            embeddings[key] = vector
            head = load_residual_mlp(
                REPO / "model" / cfg["weights_file"],
                cfg["input_dimension"], len(predictor.label_space),
                device="cpu", **cfg["architecture"]
            )
            raw = predict_probabilities(head, vector, device="cpu")[0]
            name = "prostt5" if key == "prostt5_3di" else key
            np.testing.assert_allclose(
                raw, ref[name + "_raw"], rtol=1e-6, atol=5e-6,
                equal_nan=False, err_msg=key
            )
            del head

        for mode in ("sequence_only", "structure_only", "sequence_and_structure"):
            members = predictor.config["modes"][mode]["models"]
            result = predictor.predict_from_embeddings(
                {k: embeddings[k] for k in members}, mode
            )
            np.testing.assert_allclose(
                result["scores"][0], ref[mode + "_propagated"],
                rtol=1e-6, atol=5e-6, equal_nan=False, err_msg=mode
            )
            np.testing.assert_array_equal(
                result["binary_predictions"][0], ref[mode + "_calls"], err_msg=mode
            )


if __name__ == "__main__":
    test_masked_reproduction()
    print("Downstream reproduction test: PASS")
