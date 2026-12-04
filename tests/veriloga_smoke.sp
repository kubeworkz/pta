* pta_homodyne_hybrid smoke testbench
*
* SIG_IN = 1 + 0j and LO_IN = 0 + 1j drive the compiled module, so the ideal hybrid gives
*   PD_POS = amp*(SIG + LO) -> pos_re = +amp, pos_im = +amp
*   PD_NEG = amp*(SIG - LO) -> neg_re = +amp, neg_im = -amp
* with amp = 10^(-hybrid_excess_db/20)/sqrt(2) the module's `amp` parameter.
*
* OSDI_PATH is replaced with the absolute path of the compiled pta_homodyne_hybrid.osdi
* before ngspice reads this file; tests/test_veriloga_smoke.py does that, and by hand it is
*   openvaf pta_homodyne_hybrid.va     (needs the system linker on PATH)
*   ngspice -b veriloga_smoke.sp       (after editing OSDI_PATH)
*
.control
pre_osdi OSDI_PATH
.endc

.model hybrid pta_homodyne_hybrid

Vsig_re sig_re 0 dc 1.0
Vsig_im sig_im 0 dc 0.0
Vlo_re lo_re 0 dc 0.0
Vlo_im lo_im 0 dc 1.0

* Instance nodes are the module's port list, in order.
N1 sig_re sig_im lo_re lo_im pos_re pos_im neg_re neg_im hybrid

.control
op
print v(pos_re) v(pos_im) v(neg_re) v(neg_im)
.endc

.end
