function plot_metrics_bars(results, controllers)
% PLOT_METRICS_BARS  Bar chart: NTE, ECV, total reward

    n_ctrl = length(controllers);
    NTE_vals = zeros(n_ctrl, 1);
    ECV_vals = zeros(n_ctrl, 1);
    reward_vals = zeros(n_ctrl, 1);
    NTE_err = zeros(n_ctrl, 1);
    ECV_err = zeros(n_ctrl, 1);
    reward_err = zeros(n_ctrl, 1);
    
    for c = 1:n_ctrl
        m = results.(controllers{c}).metrics;
        NTE_vals(c)    = m.NTE;
        ECV_vals(c)    = m.ECV;
        reward_vals(c) = m.total_reward;
        NTE_err(c)     = m.NTE_std;
        ECV_err(c)     = m.ECV_std;
        reward_err(c)  = m.total_reward_std;
    end
    
    ctrl_labels = cellfun(@(s) strrep(s, '_', ' '), controllers, ...
                          'UniformOutput', false);
    
    figure('Position', [100 100 1000 300]);
    
    subplot(1, 3, 1);
    bar(NTE_vals); hold on;
    errorbar(1:n_ctrl, NTE_vals, NTE_err, 'k.', 'LineWidth', 1.2);
    set(gca, 'XTickLabel', ctrl_labels);
    ylabel('NTE');
    title('Normalized Tracking Error');
    grid on;
    
    subplot(1, 3, 2);
    bar(ECV_vals); hold on;
    errorbar(1:n_ctrl, ECV_vals, ECV_err, 'k.', 'LineWidth', 1.2);
    set(gca, 'XTickLabel', ctrl_labels);
    ylabel('ECV');
    title('Expected Constraint Violations');
    grid on;
    
    subplot(1, 3, 3);
    bar(reward_vals); hold on;
    errorbar(1:n_ctrl, reward_vals, reward_err, 'k.', 'LineWidth', 1.2);
    set(gca, 'XTickLabel', ctrl_labels);
    ylabel('Total reward');
    title('Evaluation Reward');
    grid on;
    
    saveas(gcf, 'fig_metrics_bars.png');
end
