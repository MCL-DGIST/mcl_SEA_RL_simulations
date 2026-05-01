function env = create_sea_env(plant, sim, ctrl_name)
% CREATE_SEA_ENV  Observation: 7-dim (normalized), Action: 2-dim.
% Action: [p1_norm, p2_norm] for inner loop tuning.

    obs_info = rlNumericSpec([7 1], 'LowerLimit', -inf, 'UpperLimit', inf);
    obs_info.Name = 'SEA state + target + target_dot';
    
    act_info = rlNumericSpec([2 1], 'LowerLimit', -1, 'UpperLimit', 1);
    act_info.Name = sprintf('action_%s', ctrl_name);
    
    env = rlFunctionEnv(obs_info, act_info, ...
        @(a, ls) sea_step(a, ls, plant, sim, ctrl_name), ...
        @()     sea_reset(sim));
end
