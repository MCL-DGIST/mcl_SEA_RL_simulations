function results_multi = train_multiseed(plant, sim, ctrl_name, n_seeds, n_episodes)
% TRAIN_MULTISEED  DDPG training with progress display:
%   - MATLAB's built-in training-progress plot (one window per seed)
%   - Console summary every 10 episodes via logger
%
% The logger uses a persistent plot callback by using MaxEpisodes and
% letting MATLAB's default logging run. We also print brief markers
% when each seed starts/ends.

    fprintf('\n==== Multi-seed DDPG training: %s (%d seeds, %d eps) ====\n', ...
            ctrl_name, n_seeds, n_episodes);
    
    reward_history = zeros(n_episodes, n_seeds);
    final_agents   = cell(n_seeds, 1);
    metrics_list   = struct([]);
    
    for s = 1:n_seeds
        fprintf('\n  ----- Seed %d/%d -----\n', s, n_seeds);
        fprintf('  (A MATLAB training-progress window will open. '); 
        fprintf('Close it after each seed or leave it.)\n');
        rng(s * 17 + 3);
        
        env   = create_sea_env(plant, sim, ctrl_name);
        agent = create_ddpg_agent(env);
        
        train_opts = rlTrainingOptions(...
            'MaxEpisodes',                n_episodes, ...
            'MaxStepsPerEpisode',         round(sim.ep_time / (1/sim.policy_rate)), ...
            'ScoreAveragingWindowLength', 20, ...
            'StopTrainingCriteria',       'EpisodeCount', ...
            'StopTrainingValue',          n_episodes, ...
            'Verbose',                    true, ...        % enable per-episode console log
            'Plots',                      'training-progress');  % open MATLAB's built-in plot
        
        t_start = tic;
        stats = train(agent, env, train_opts);
        t_elapsed = toc(t_start);
        
        ep_reward = stats.EpisodeReward(:);
        n_have = length(ep_reward);
        if n_have < n_episodes
            ep_reward(end+1:n_episodes) = ep_reward(end);
        end
        reward_history(:, s) = ep_reward(1:n_episodes);
        
        final_agents{s} = agent;
        
        % Evaluate trained policy
        [m, ~] = evaluate_policy(agent, env, plant, sim, 10);
        if isempty(metrics_list); metrics_list = m;
        else; metrics_list(s) = m; end
        
        fprintf('\n  [Seed %d done in %.1f min] ', s, t_elapsed/60);
        fprintf('Final avg reward (last 20): %.2f | NTE: %.3f\n', ...
                mean(ep_reward(end-19:end)), m.NTE);
        
        % Print sparse progress summary (every 10 episodes)
        fprintf('  Progress summary:\n');
        for ep = 10:10:n_episodes
            if ep <= length(ep_reward)
                lo = max(1, ep-9);
                fprintf('    Ep %3d: reward=%7.2f  (avg last 10: %7.2f)\n', ...
                        ep, ep_reward(ep), mean(ep_reward(lo:ep)));
            end
        end
    end
    
    % Smoothed curves
    window = 20;
    smoothed = zeros(size(reward_history));
    for s = 1:n_seeds
        smoothed(:, s) = movmean(reward_history(:, s), window);
    end
    
    results_multi.reward_history    = reward_history;
    results_multi.smoothed_history  = smoothed;
    results_multi.avg_reward_mean   = mean(smoothed, 2);
    results_multi.avg_reward_std    = std(smoothed, 0, 2);
    results_multi.final_agents      = final_agents;
    results_multi.metrics_per_seed  = metrics_list;
end
