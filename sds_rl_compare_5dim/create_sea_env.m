function env = create_sea_env(plant, sim, ctrl_name)
% Observation: 7-dim, Action: 5-dim
% Action: [Kp_out, Kd_out, p1, p2, q_des_delta]
%   q_des_delta is relative: q_des = q_target + q_des_delta

    obs_info = rlNumericSpec([7 1], 'LowerLimit', -inf, 'UpperLimit', inf);
    obs_info.Name = 'SEA state + target + target_dot';
    
    act_info = rlNumericSpec([5 1], 'LowerLimit', -1, 'UpperLimit', 1);
    act_info.Name = sprintf('action_%s', ctrl_name);
    
    env = rlFunctionEnv(obs_info, act_info, ...
        @(a, ls) sea_step(a, ls, plant, sim, ctrl_name), ...
        @()     sea_reset(sim));
end
