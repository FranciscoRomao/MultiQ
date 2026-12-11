// A small hand-written circuit, to show that MultiQ compiles any OpenQASM 2 circuit,
// not only the benchmarks in data/benchmarks.
OPENQASM 2.0;
include "qelib1.inc";
qreg q[6];
h q[0];
cx q[0], q[1];
rz(0.3) q[1];
cx q[1], q[2];
h q[3];
cz q[2], q[3];
cx q[3], q[4];
ry(1.2) q[4];
cx q[4], q[5];
cz q[0], q[5];
h q[5];
