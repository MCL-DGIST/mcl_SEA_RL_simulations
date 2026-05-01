function env = create_sea_env(plant, sim, ctrl_name)
% CREATE_SEA_ENV  Observation: 7-dim, Action: 4-dim.
% Action: [Kp_out_norm, Kd_out_norm, p1_norm, p2_norm]

    obs_info = rlNumericSpec([7 1], 'LowerLimit', -inf, 'UpperLimit', inf);
    obs_info.Name = 'SEA state + target + target_dot';
    
    act_info = rlNumericSpec([4 1], 'LowerLimit', -1, 'UpperLimit', 1);
    act_info.Name = sprintf('action_%s', ctrl_name);
    
    env = rlFunctionEnv(obs_info, act_info, ...
        @(a, ls) sea_step(a, ls, plant, sim, ctrl_name), ...
        @()     sea_reset(sim));
end
