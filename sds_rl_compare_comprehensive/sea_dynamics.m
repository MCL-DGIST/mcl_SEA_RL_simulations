function xdot = sea_dynamics(x, tau_m, plant, tau_dist_load)
% SEA_DYNAMICS  Series elastic actuator dynamics.
% States: x = [q_m, qdot_m, q_l, qdot_l]'
% tau_m        : motor torque command
% tau_dist_load: optional external disturbance torque on load (default 0)

    if nargin < 4
        tau_dist_load = 0;
    end
    
    q_m  = x(1);   qd_m = x(2);
    q_l  = x(3);   qd_l = x(4);
    
    tau_s = plant.Ks * (q_m - q_l);
    
    qdd_m = (tau_m - tau_s - plant.Bm * qd_m) / plant.Jm;
    qdd_l = (tau_s - plant.Bl * qd_l + tau_dist_load) / plant.Jl;
    
    xdot = [qd_m; qdd_m; qd_l; qdd_l];
end
