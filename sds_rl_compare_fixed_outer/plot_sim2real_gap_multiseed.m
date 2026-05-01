function plot_sim2real_gap_multiseed(results, controllers)
% PLOT_SIM2REAL_GAP_MULTISEED  Nominal vs perturbed reward with error bars.

    n_ctrl = length(controllers);
    nominal_mean = zeros(n_ctrl, 1);   nominal_std = zeros(n_ctrl, 1);
    perturb_mean = zeros(n_ctrl, 1);   perturb_std = zeros(n_ctrl, 1);
    
    for c = 1:n_ctrl
        m_arr = results.(controllers{c}).metrics_per_seed;
        nominal_mean(c) = mean([m_arr.total_reward]);
        nominal_std(c)  = std([m_arr.total_reward]);
        perturb_mean(c) = results.(controllers{c}).perturbed.reward_mean;
        perturb_std(c)  = results.(controllers{c}).perturbed.reward_std;
    end
    
    ctrl_labels = cellfun(@(s) strrep(s, '_', ' '), controllers, ...
                          'UniformOutput', false);
    
    figure('Position', [100 100 700 420]);
    x = 1:n_ctrl;
    bar_width = 0.35;
    
    bar(x - bar_width/2, nominal_mean, bar_width, ...
        'FaceColor', [0.4 0.7 0.9], 'DisplayName', 'Nominal plant');
    hold on;
    bar(x + bar_width/2, perturb_mean, bar_width, ...
        'FaceColor', [0.9 0.5 0.4], 'DisplayName', 'Perturbed (+20% J_l)');
    errorbar(x - bar_width/2, nominal_mean, nominal_std, ...
             'k.', 'LineWidth', 1.3, 'CapSize', 6, 'HandleVisibility', 'off');
    errorbar(x + bar_width/2, perturb_mean, perturb_std, ...
             'k.', 'LineWidth', 1.3, 'CapSize', 6, 'HandleVisibility', 'off');
    
    set(gca, 'XTick', x, 'XTickLabel', ctrl_labels, 'FontSize', 11);
    ylabel('Total Reward');
    title('Sim-to-Real Gap (mean \pm std across seeds)');
    legend('Location', 'southeast');
    grid on;
    
    saveas(gcf, 'fig_sim2real_multiseed.png');
end
