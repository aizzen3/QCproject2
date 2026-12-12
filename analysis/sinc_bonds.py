"""Compare MPS bond caps for the eight-qubit positive sinc notebook."""
import csv
from pathlib import Path

import numpy as np
import quimb.tensor as qtn
from qiskit.quantum_info import Statevector
from qiskit_mps_initializer.datatypes import QuantumState


def sinc_target(n=8):
    size = 2**n
    x = (np.arange(size) - (size - 1) / 2) * (16e-6 / size)
    # Constant phase and height factors cancel in the normalization.
    signal = np.sinc(4e6 * x / np.pi)
    signal -= signal.min()
    return np.sqrt(signal / signal.sum()).astype(complex)


def compare(target, cap):
    n = int(np.log2(target.size))

    def compress(vector):
        return qtn.MatrixProductState.from_dense(
            vector, dims=[2] * n, max_bond=cap
        )

    phi = compress(target).to_dense().ravel()
    phi /= np.linalg.norm(phi)
    overlap = abs(np.vdot(target, phi)) ** 2
    for layer in range(21):
        residual = phi.copy()
        if layer:
            state = QuantumState.from_dense_data(data=phi.copy(), normalize=True)
            circuit = state.generate_mps_initializer_circuit(number_of_layers=layer)
            residual = Statevector(phi).evolve(circuit.inverse()).data
        fidelity = abs(residual[0]) ** 2
        mps = compress(residual)
        for cut in range(1, n):
            values = mps.copy().singular_values(cut)
            for index, value in enumerate(values, start=1):
                yield cap, layer, cut, index, value, overlap, fidelity


if __name__ == "__main__":
    path = Path("sinc_bonds.csv")
    target = sinc_target()
    with path.open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["cap", "layer", "cut", "index", "singular_value",
                         "target_overlap_squared", "zero_fidelity"])
        for cap in (2, 3):
            writer.writerows(compare(target, cap))
    print(path.resolve())
