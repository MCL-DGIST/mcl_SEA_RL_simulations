function agent = create_ddpg_agent(env)
% CREATE_DDPG_AGENT  DDPG for 7-dim obs, 2-dim action. CPU only.

    obs_info = getObservationInfo(env);
    act_info = getActionInfo(env);
    n_obs = obs_info.Dimension(1);
    n_act = act_info.Dimension(1);
    
    %% Actor
    actor_net = [
        featureInputLayer(n_obs, 'Name', 'state')
        fullyConnectedLayer(64, 'Name', 'fc1')
        reluLayer('Name', 'relu1')
        fullyConnectedLayer(64, 'Name', 'fc2')
        reluLayer('Name', 'relu2')
        fullyConnectedLayer(n_act, 'Name', 'fc3')
        tanhLayer('Name', 'action')
    ];
    actor_net = dlnetwork(layerGraph(actor_net));
    actor = rlContinuousDeterministicActor(actor_net, obs_info, act_info);
    
    %% Critic
    state_path = [
        featureInputLayer(n_obs, 'Name', 'state')
        fullyConnectedLayer(64, 'Name', 'fc_s1')
        reluLayer('Name', 'relu_s1')
        fullyConnectedLayer(64, 'Name', 'fc_s2')
    ];
    action_path = [
        featureInputLayer(n_act, 'Name', 'action')
        fullyConnectedLayer(64, 'Name', 'fc_a1')
    ];
    merged_path = [
        additionLayer(2, 'Name', 'add')
        reluLayer('Name', 'relu_m')
        fullyConnectedLayer(1, 'Name', 'Q')
    ];
    
    critic_net = layerGraph(state_path);
    critic_net = addLayers(critic_net, action_path);
    critic_net = addLayers(critic_net, merged_path);
    critic_net = connectLayers(critic_net, 'fc_s2', 'add/in1');
    critic_net = connectLayers(critic_net, 'fc_a1', 'add/in2');
    critic_net = dlnetwork(critic_net);
    
    critic = rlQValueFunction(critic_net, obs_info, act_info, ...
        'ObservationInputNames', 'state', ...
        'ActionInputNames',      'action');
    
    %% DDPG options
    agent_opts = rlDDPGAgentOptions(...
        'SampleTime',            1/50, ...
        'DiscountFactor',        0.99, ...
        'MiniBatchSize',         128, ...
        'ExperienceBufferLength', 1e5, ...
        'TargetSmoothFactor',    5e-3);
    
    agent_opts.NoiseOptions.StandardDeviation          = 0.3;
    agent_opts.NoiseOptions.StandardDeviationDecayRate = 3e-5;
    agent_opts.NoiseOptions.StandardDeviationMin       = 0.05;
    
    agent_opts.ActorOptimizerOptions.LearnRate  = 1e-4;
    agent_opts.CriticOptimizerOptions.LearnRate = 1e-3;
    
    agent_opts.ActorOptimizerOptions.GradientThreshold  = 1;
    agent_opts.CriticOptimizerOptions.GradientThreshold = 1;
    
    agent = rlDDPGAgent(actor, critic, agent_opts);
end
