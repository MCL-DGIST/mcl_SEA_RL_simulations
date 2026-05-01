function xdot = sea_dynamics(x, tau_m, plant)
% SEA_DYNAMICS  4-state SEA model: [q_m, qdot_m, q_l, qdot_l]

    q_m    = x(1);
    qd_m   = x(2);
    q_l    = x(3);
    qd_l   = x(4);
    
    tau_s = plant.Ks * (q_m - q_l);
    
    qdd_m = (tau_m - plant.Bm * qd_m - tau_s) / plant.Jm;
    qdd_l = (tau_s - plant.Bl * qd_l) / plant.Jl;
    
    xdot = [qd_m; qdd_m; qd_l; qdd_l];
end
