from bqs import pQAOACircuit as bqs_pQAOACircuit
from bqs import pQAOA, COBYLA, QAOA
import cirq

# 分布式QAOA封装
class DistributedpQAOACircuit(bqs_pQAOACircuit):
    def __init__(self, model, models, p=1, hyperparameters=None,
                 remote_pairs=None, **kwargs):
        self.models = models
        self.remote_pairs = remote_pairs or []
        self._remote_inserted = False
        super().__init__(model=model, models=models, p=p,
                         hyperparameters=hyperparameters, **kwargs)

    # -------- 内部工具 --------
    def _var_to_slice_idx(self, var_name):
        """
        返回 (slice_idx, local_qubit_name)
        """
        for slice_idx, mdl in enumerate(self.models):
            if var_name in mdl.variables:
                return slice_idx, var_name
        return None, None

    # -------- 主逻辑 --------
    def get_circuit_from_hyperparameters(self, hyperparameters=None):
        circuits = super().get_circuit_from_hyperparameters(hyperparameters)

        if not self._remote_inserted:
            # 为每对远程变量插入 Bell-态隐形传态 CZ
            for var1, var2 in self.remote_pairs:
                # 找到 slice 和本地 qubit
                slice1, idx1 = self._var_to_slice_idx(var1)
                slice2, idx2 = self._var_to_slice_idx(var2)
                if slice1 is None or slice2 is None:
                    continue

                q1 = self.qaoa_slices[slice1].qubit_name_to_object[var1]
                q2 = self.qaoa_slices[slice2].qubit_name_to_object[var2]

                # 共享 Bell 态的辅助位
                bell0 = cirq.NamedQubit(f'Bell0_{var1}_{var2}')
                bell1 = cirq.NamedQubit(f'Bell1_{var1}_{var2}')

                # Bell 态
                circuits[slice1].append([cirq.H(bell0), cirq.CNOT(bell0, bell1)])

                # 本地 CZ（等价于远程）
                circuits[slice1].append(cirq.CZ(q1, bell0))

                # Bell 测量
                circuits[slice1].append([
                    cirq.CNOT(q1, bell0),
                    cirq.CNOT(bell1, q2),
                    cirq.H(bell1),
                    cirq.measure(bell0, key=f'm0_{var1}_{var2}'),
                    cirq.measure(bell1, key=f'm1_{var1}_{var2}')
                ])

                # 经典通信 + Pauli 修正
                circuits[slice2].append([
                    cirq.X(q2).with_classical_controls(f'm0_{var1}_{var2}'),
                    cirq.Z(q1).with_classical_controls(f'm1_{var1}_{var2}')
                ])

            self._remote_inserted = True
        return circuits

class DistributedQAOA(pQAOA):
    def __init__(self, model, models, p=1, hyperparameters=None,
                 remote_pairs=None, **kwargs):
        self.remote_pairs = remote_pairs
        super().__init__(model=model, models=models, p=p,
                         hyperparameters=hyperparameters, **kwargs)

    def _set_circuit(self):
        self.circuit = DistributedpQAOACircuit(
            model=self.model,
            models=self.models,
            p=self.p,
            hyperparameters=self.hyperparameters,
            remote_pairs=self.remote_pairs
        )

if __name__ == "__main__":
    print("I'm Li FengShun")