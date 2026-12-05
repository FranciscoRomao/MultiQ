OPENQASM 2.0;
// CZ(0,1) twice in a row: with reuse, the atoms stay in the entanglement zone and the
// second CZ layer has no movement.
include "qelib1.inc";
qreg q[3];
h q[0]; h q[1]; h q[2];
cz q[0],q[2];
rx(0.3) q[0]; rx(0.5) q[1];
cz q[0],q[1];
rx(0.7) q[0]; rx(0.9) q[1];
cz q[0],q[1];
rx(1.1) q[0]; rx(1.3) q[1];
