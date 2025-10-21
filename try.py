import paradance as para

print(para.__version__)

df = para.CSVLoader(
    file_path='./',
    file_name='samples_public',
).df
selected_columns=['pXTR_0', 'pXTR_1', 'pXTR_2', 'pXTR_3']
equation_eval_str = '1 + weights[0] * columns[0] + weights[1] * columns[1] + weights[2] * columns[1]* columns[2] + weights[3] * columns[3]'
equation_type = 'free_style'
weights_num=4

cal = para.Calculator(
    df=df,
    selected_columns=selected_columns,
    equation_type=equation_type, # "sum" or "product" or "free_style or "json"
    equation_eval_str=equation_eval_str,
    rerank_eval_str='side_info_1 + 10 * overall_score * side_info_2',
)
formula = "2*targets[0]+targets[1]"

ob = para.MultipleObjective(
    calculator=cal,
    direction="maximize",
    formula=formula,
    weights_num=weights_num,
    free_style_lower_bound=[0, -1, 1, -1],
    free_style_upper_bound=[1, 10, 100, 0],
    study_name="Make China Great Again",
)

ob.add_evaluator(
    flag="auc",
    target_column="click",
)

ob.add_evaluator(
    flag="auc",
    target_column="share",
)

para.optimize_run(ob, n_trials=1000)