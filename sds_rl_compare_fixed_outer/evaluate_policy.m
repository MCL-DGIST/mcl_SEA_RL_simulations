function [metrics, traj] = evaluate_policy(agent, env, plant, sim, n_episodes)
% EVALUATE_POLICY  Run trained policy, log trajectory + parameter evolution.

    NTE_all    = zeros(n_episodes, 1);
    reward_all = zeros(n_episodes, 1);
    traj       = cell(n_episodes, 1);
    
    for ep = 1:n_episodes
        data = run_one_episode(agent, env, sim);
        
        q_range = 2 * sim.sine.A_fixed;
        NTE_step  = abs(data.q_target_series - data.q_l) / q_range;
        NTE_all(ep) = mean(NTE_step);
        reward_all(ep) = sum(data.rewards);
        traj{ep} = data;
    end
    
    metrics.NTE              = mean(NTE_all);
    metrics.NTE_std          = std(NTE_all);
    metrics.total_reward     = mean(reward_all);
    metrics.total_reward_std = std(reward_all);
    metrics.ECV              = 0;
    metrics.ECV_std          = 0;
end

% -------------------------------------------------------------------------
function data = run_one_episode(agent, env, sim)
    if isprop(agent, 'UseExplorationPolicy')
        agent.UseExplorationPolicy = false;
    end
    
    obs = reset(env);
    is_done = false;
    
    t_list             = [];
    u_ref_log          = [];
    q_l_list           = [];
    q_m_list           = [];
    q_target_list      = [];
    qdot_target_list   = [];
    action_list        = [];
    p1_target_list     = [];
    p2_target_list     = [];
    reward_list        = [];
    
    k = 0;
    dt_policy = 1 / sim.policy_rate;
    scales = sim.obs_scales;
    
    while ~is_done
        k = k + 1;
        action_raw = getAction(agent, obs);
        if iscell(action_raw); action_raw = action_raw{1}; end
        action_val = action_raw(:);
        
        % De-normalize obs for logging
        q_m_cur       = obs(1) * scales(1);
        qd_m_cur      = obs(2) * scales(2);
        q_l_cur       = obs(3) * scales(3);
        qd_l_cur      = obs(4) * scales(4);
        q_target_t    = obs(5) * scales(5);
        qdot_target_t = obs(6) * scales(6);
        
        % Compute u_ref from outer PD (same as in lowlevel_ctrl)
        e_q     = q_target_t    - q_l_cur;
        edot_q  = qdot_target_t - qd_l_cur;
        u_ref_cmd = sim.Kp_outer * e_q + sim.Kd_outer * edot_q;
        u_ref_cmd = max(-5, min(5, u_ref_cmd));
        
        % Policy parameter targets
        p1_target = sim.p1_range.mid + action_val(1) * sim.p1_range.half;
        p2_target = sim.p2_range.mid + action_val(2) * sim.p2_range.half;
        
        [next_obs, reward, is_done, ~] = step(env, action_val);
        
        t_list(end+1, 1)           = (k-1) * dt_policy;
        u_ref_log(end+1, 1)        = u_ref_cmd;
        q_m_list(end+1, 1)         = q_m_cur;
        q_l_list(end+1, 1)         = q_l_cur;
        q_target_list(end+1, 1)    = q_target_t;
        qdot_target_list(end+1, 1) = qdot_target_t;
        action_list(end+1, :)      = action_val';
        p1_target_list(end+1, 1)   = p1_target;
        p2_target_list(end+1, 1)   = p2_target;
        reward_list(end+1, 1)      = reward;
        
        obs = next_obs;
    end
    
    % Reconstruct rate-limited applied params
    p1_applied = reconstruct_rate_lim(p1_target_list, sim.p1_range.mid, sim.p1_rate, ...
                                       sim.p1_range.mid - sim.p1_range.half, ...
                                       sim.p1_range.mid + sim.p1_range.half);
    p2_applied = reconstruct_rate_lim(p2_target_list, sim.p2_range.mid, sim.p2_rate, ...
                                       sim.p2_range.mid - sim.p2_range.half, ...
                                       sim.p2_range.mid + sim.p2_range.half);
    
    data.t                  = t_list;
    data.u_ref              = u_ref_log;           % from outer PD (fixed)
    data.u_ref_applied      = u_ref_log;           % same (no rate limit on u_ref now)
    data.q_m                = q_m_list;
    data.q_l                = q_l_list;
    data.q_target_series    = q_target_list;
    data.qdot_target_series = qdot_target_list;
    data.actions            = action_list;
    data.p1_target          = p1_target_list;
    data.p1_applied         = p1_applied;
    data.p2_target          = p2_target_list;
    data.p2_applied         = p2_applied;
    data.rewards            = reward_list;
end

% -------------------------------------------------------------------------
function applied = reconstruct_rate_lim(targets, init_val, max_rate, lo, hi)
    applied = zeros(size(targets));
    prev = init_val;
    for i = 1:length(targets)
        delta = targets(i) - prev;
        delta = max(-max_rate, min(max_rate, delta));
        v = prev + delta;
        v = max(lo, min(hi, v));
        applied(i) = v;
        prev = v;
    end
end
