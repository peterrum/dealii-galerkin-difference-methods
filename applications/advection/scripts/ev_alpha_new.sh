rm *.evalpha

for i in 9.9999e-01 9.5367e-07; do
  echo "alpha: "$i | tee -a m_ev_3_0.evalpha
  ./advection-ev-new --compute_kappa_m --fe_degree 3 --n_subdivisions 64 --n_ghost_cells 0 | tee -a m_ev_3_0.evalpha
done

for i in 9.9999e-01 5.0000e-01   2.5000e-01   1.2500e-01   6.2500e-02   3.1250e-02   1.5625e-02   7.8125e-03   3.9062e-03 1.9531e-03   9.7656e-04   4.8828e-04   2.4414e-04   1.2207e-04   6.1035e-05   3.0518e-05   1.5259e-05 7.6294e-06   3.8147e-06   1.9073e-06   9.5367e-07; do
  echo "alpha: "$i | tee -a m_ev_3_1.evalpha
  ./advection-ev-new --compute_kappa_m --fe_degree 3 --n_subdivisions 64 --n_ghost_cells 1 --alpha $i | tee -a m_ev_3_1.evalpha
done

for i in 9.9999e-01 5.0000e-01   2.5000e-01   1.2500e-01   6.2500e-02   3.1250e-02   1.5625e-02   7.8125e-03   3.9062e-03 1.9531e-03   9.7656e-04   4.8828e-04   2.4414e-04   1.2207e-04   6.1035e-05   3.0518e-05   1.5259e-05 7.6294e-06   3.8147e-06   1.9073e-06   9.5367e-07; do
  echo "alpha: "$i | tee -a m_ev_3_2.evalpha
  ./advection-ev-new --compute_kappa_m --fe_degree 3 --n_subdivisions 64 --n_ghost_cells 2 --alpha $i | tee -a m_ev_3_2.evalpha
done

for i in 9.9999e-01 5.0000e-01   2.5000e-01   1.2500e-01   6.2500e-02   3.1250e-02   1.5625e-02   7.8125e-03   3.9062e-03 1.9531e-03   9.7656e-04   4.8828e-04   2.4414e-04   1.2207e-04   6.1035e-05   3.0518e-05   1.5259e-05 7.6294e-06   3.8147e-06   1.9073e-06   9.5367e-07; do
  echo "alpha: "$i | tee -a m_ev_3_3.evalpha
  ./advection-ev-new --compute_kappa_m --fe_degree 3 --n_subdivisions 64 --n_ghost_cells 2 --alpha $i --disable_ghost_penalty | tee -a m_ev_3_3.evalpha
done





for i in 9.9999e-01 9.5367e-07; do
  echo "alpha: "$i | tee -a m_ev_5_0.evalpha
  ./advection-ev-new --compute_kappa_m --fe_degree 5 --n_subdivisions 64 --n_ghost_cells 0 | tee -a m_ev_5_0.evalpha
done

for i in 9.9999e-01 5.0000e-01   2.5000e-01   1.2500e-01   6.2500e-02   3.1250e-02   1.5625e-02   7.8125e-03   3.9062e-03 1.9531e-03   9.7656e-04   4.8828e-04   2.4414e-04   1.2207e-04   6.1035e-05   3.0518e-05   1.5259e-05 7.6294e-06   3.8147e-06   1.9073e-06   9.5367e-07; do
  echo "alpha: "$i | tee -a m_ev_5_1.evalpha
  ./advection-ev-new --compute_kappa_m --fe_degree 5 --n_subdivisions 64 --n_ghost_cells 1 --alpha $i | tee -a m_ev_5_1.evalpha
done

for i in 9.9999e-01 5.0000e-01   2.5000e-01   1.2500e-01   6.2500e-02   3.1250e-02   1.5625e-02   7.8125e-03   3.9062e-03 1.9531e-03   9.7656e-04   4.8828e-04   2.4414e-04   1.2207e-04   6.1035e-05   3.0518e-05   1.5259e-05 7.6294e-06   3.8147e-06   1.9073e-06   9.5367e-07; do
  echo "alpha: "$i | tee -a m_ev_5_2.evalpha
  ./advection-ev-new --compute_kappa_m --fe_degree 5 --n_subdivisions 64 --n_ghost_cells 2 --alpha $i | tee -a m_ev_5_2.evalpha
done

for i in 9.9999e-01 5.0000e-01   2.5000e-01   1.2500e-01   6.2500e-02   3.1250e-02   1.5625e-02   7.8125e-03   3.9062e-03 1.9531e-03   9.7656e-04   4.8828e-04   2.4414e-04   1.2207e-04   6.1035e-05   3.0518e-05   1.5259e-05 7.6294e-06   3.8147e-06   1.9073e-06   9.5367e-07; do
  echo "alpha: "$i | tee -a m_ev_5_3.evalpha
  ./advection-ev-new --compute_kappa_m --fe_degree 5 --n_subdivisions 64 --n_ghost_cells 3 --alpha $i | tee -a m_ev_5_3.evalpha
done

for i in 9.9999e-01 5.0000e-01   2.5000e-01   1.2500e-01   6.2500e-02   3.1250e-02   1.5625e-02   7.8125e-03   3.9062e-03 1.9531e-03   9.7656e-04   4.8828e-04   2.4414e-04   1.2207e-04   6.1035e-05   3.0518e-05   1.5259e-05 7.6294e-06   3.8147e-06   1.9073e-06   9.5367e-07; do
  echo "alpha: "$i | tee -a m_ev_5_4.evalpha
  ./advection-ev-new --compute_kappa_m --fe_degree 5 --n_subdivisions 64 --n_ghost_cells 3 --alpha $i --disable_ghost_penalty | tee -a m_ev_5_4.evalpha
done





for i in *.evalpha; do
  cat $i | grep "alpha:" | awk -F ':' '{print $2}' >| temp0.out
  cat $i | grep "condition number:" | awk -F ':' '{print $2}' >| temp1.out
  paste -d, temp0.out temp1.out >| $i
done
