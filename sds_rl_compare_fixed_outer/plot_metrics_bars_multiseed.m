function plot_metrics_bars_multiseed(results, controllers)
% PLOT_METRICS_BARS_MULTISEED  Bar chart with error bars from seeds.

    n_ctrl = length(controllers);
    NTE_vals    = zeros(n_ctrl, 1);   NTE_err    = zeros(n_ctrl, 1);
    reward_vals = zeros(n_ctrl, 1);   reward_err = zeros(n_ctrl, 1);
    
    for c = 1:n_ctrl
        m_arr = results.(controllers{c}).metrics_per_seed;
        NTE_vals(c)    = mean([m_arr.NTE]);
        NTE_err(c)     = std([m_arr.NTE]);
        reward_vals(c) = mean([m_arr.total_reward]);
        reward_err(c)  = std([m_arr.total_reward]);
    end
    
    ctrl_labels = cellfun(@(s) strrep(s, '_', ' '), controllers, ...
                          'UniformOutput', false);
    
    figure('Position', [100 100 800 320]);
    
    subplot(1, 2, 1);
    bar(NTE_vals, 'FaceColor', [0.4 0.6 0.9]); hold on;
    errorbar(1:n_ctrl, NTE_vals, NTE_err, 'k.', 'LineWidth', 1.3, ...
             'CapSize', 8);
    set(gca, 'XTickLabel', ctrl_labels, 'FontSize', 11);
    ylabel('NTE');
    title('Normalized Tracking Error');
    grid on;
    
    subplot(1, 2, 2);
    bar(reward_vals, 'FaceColor', [0.4 0.8 0.5]); hold on;
    errorbar(1:n_ctrl, reward_vals, reward_err, 'k.', 'LineWidth', 1.3, ...
             'CapSize', 8);
    set(gca, 'XTickLabel', ctrl_labels, 'FontSize', 11);
    ylabel('Total Reward');
    title('Evaluation Reward');
    grid on;
    
    saveas(gcf, 'fig_metrics_multiseed.png');
end
