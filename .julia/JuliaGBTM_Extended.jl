module JuliaGBTM

using CSV, DataFrames, LinearAlgebra, Random, Statistics

export TrajectoryModel, run_gbtm_analysis, run_gbtm_model_selection, print_model_summary, print_model_comparison_table, export_trajectory_data, export_standardized_trajectories, export_log_trajectories

# ================================
# 数据结构定义
# ================================
struct TrajectoryModel
    degree::Int
    ngroups::Int
    coefficients::Matrix{Float64}
    variances::Vector{Float64}
    group_probs::Vector{Float64}
    group_counts::Vector{Int}        # ✅ 每组硬分配人数（按ID）
    group_props_hard::Vector{Float64}  # ✅ 每组硬分配比例（按ID）
    loglik::Float64
    aic::Float64
    bic::Float64
    app::Vector{Float64}
    occ::Vector{Float64}
    time_mean::Float64        # ✅ 新增
    time_std::Float64         # ✅ 新增
    scaling_method::Symbol    # ✅ 新增
    scaling_params::Dict{String,Tuple{Float64,Float64}}
    # dropout_probs::Vector{Float64}
# ✅ 新增
end

# ================================
# 工具函数
# ================================
function logaddexp(a::Float64, b::Float64)
    max_val = max(a, b)
    return max_val + log1p(exp(-abs(a - b)))
end

function impute_missing!(y, X, posterior, coeffs, missing_mask)
    ngroups = size(coeffs, 1)
    for i in eachindex(y)
        if missing_mask[i]   # ★只更新“原来是缺失”的位置
            y_imp = 0.0
            for g in 1:ngroups
                y_imp += posterior[i, g] * dot(X[i, :], coeffs[g, :])
            end
            y[i] = y_imp
        end
    end
end


function create_design_matrix(time_points::Vector{Float64}, degree::Int)
    σ = std(time_points)
    σ = σ < 1e-6 ? 1.0 : σ
    X = hcat([(time_points ./ σ) .^ p for p in 0:degree]...)
    return X  # 加扰动防止 X'X 奇异
end



function robust_solve(X, y, weights)
    if any(isnan.(weights)) || any(isinf.(weights))
        error("非法权重值 (NaN/Inf)")
    end

    # ✅ 参考 R 包：如果某组权重全为 0（空组），用全 1 权重回归一次避免奇异
    if sum(weights) < 1e-12
        weights = ones(length(weights))
    end

    XtWX = X' * Diagonal(weights) * X
    λ = 1e-4 * size(X, 2) * norm(XtWX)
    λ = max(λ, 1e-8)   # 防止 λ=0

    return (XtWX + λ * I) \ (X' * (weights .* y))
end

# ================================
# 主模型函数
# ================================
# 主模型函数（改为群体级标准化）
function run_gbtm_analysis(
    file_path::String,
    id_col::String,
    time_col::String,
    value_col::String;
    degree::Int=1,
    ngroups::Int=2,
    max_iter::Int=30,
    tol::Float64=1e-4,
    nstart::Int=5,
    # dropout_col::String="dropout",  # 0/1 向量，标记每行是否终止
    scaling_method::Symbol=:log  # ✅
)
    df = DataFrame(CSV.File(file_path; missingstring=["NA", "null", ""]))
    df[!, id_col] = string.(df[!, id_col])
    sort!(df, [id_col, time_col])  # ★保证同一个人是连续的（和 R 一样）
    # ✅ 使用群体级 Z-score 标准化
 # === 按ID标准化 - 严格遵循本地log_center逻辑 ===
    gdf = groupby(df, id_col)
    scaling_params = Dict{String,Tuple{Float64,Float64}}()
    valid_id_idx = Int[]  # 记录有效ID索引

    for subdf in gdf
        uid = first(subdf[!, id_col])
        original_values = subdf[!, value_col]
        non_missing = skipmissing(original_values)

    # ✅ 剔除观测数 < 3 的 ID（可选增强稳健性）
    count(!ismissing, original_values) < 3 && continue
# ✅ 严格遵循本地log_center逻辑
        if scaling_method == :log
            # 检查非正值（本地脚本会报错）
            if any(x -> x <= 0, non_missing)
                error("ID $uid 包含非正值，无法应用对数中化")
            end

            # 计算对数化
            scaled_values = [ismissing(v) ? missing : log(v) for v in original_values]
            scaling_params[uid] = (0.0, 1.0)  # 标记为纯log变换
            # for i in eachindex(original_values)
            #     if !ismissing(original_values[i])
            #         log_values[i] = log(original_values[i])
            #     else
            #         log_values[i] = missing
            #     end
            # end
            # μ = mean(skipmissing(log_values))
            # scaled_values = log_values .- μ
            # scaling_params[uid] = (exp(μ), 1.0)  # 存储逆变换参数
        else
            # Z-score标准化（备用）
            μ = mean(non_missing)
            σ = std(non_missing)
            σ = σ < 1e-6 ? 1.0 : σ
            scaled_values = [ismissing(v) ? missing : (v - μ)/σ for v in original_values]
            scaling_params[uid] = (μ, σ)  # 存储逆变换参数
        end
        # 更新数据
        idxs = parentindices(subdf)[1]
        df[idxs, value_col] = scaled_values
        push!(valid_id_idx, idxs...)
    end

    # 仅保留有效ID
    df = df[valid_id_idx, :]
    # === 标准化结束 ===
################################
# === 缺失值初始填充 - 严格遵循本地逻辑 ===
    value_vec = df[!, value_col]
    missing_mask = ismissing.(value_vec)

    non_missing_vals = skipmissing(value_vec)
    global_mean = isempty(non_missing_vals) ? 0.0 : mean(non_missing_vals)

    # ✅ 本地逻辑：全局均值填充
    for i in eachindex(value_vec)
        if ismissing(value_vec[i])
            value_vec[i] = global_mean
        end
    end

    y = Float64.(value_vec)
    time = Float64.(df[!, time_col])
    ids = df[!, id_col]

############################################
    # === 时间标准化 - 严格遵循本地逻辑 ===
    time_mean = mean(time)
    time_std = std(time)
    time_std = time_std < 1e-6 ? 1.0 : time_std  # 防止除零

    # valid_idx = (time .>= -24) .& (time .<= 0)
    # y = y[valid_idx]
    # time = time[valid_idx]
    # ids = ids[valid_idx]
#####################################################
    # ✅ 构建设计矩阵（使用标准化时间）
    X = ones(length(time), degree + 1)
    std_time = (time .- time_mean) ./ time_std

    for j in 1:degree
        X[:, j+1] .= std_time .^ j
    end
    ##################################


    n = length(y)

    # ===== 新增：构造“行 -> ID”的映射（非常关键）=====
    id_index = Vector{Int}(undef, n)
    id_start = Int[]
    id_end   = Int[]
    unique_ids = String[]

    cur = ids[1]
    push!(unique_ids, cur)
    push!(id_start, 1)
    gid = 1

    for i in 1:n
        if ids[i] != cur
            push!(id_end, i-1)
            cur = ids[i]
            gid += 1
            push!(unique_ids, cur)
            push!(id_start, i)
        end
        id_index[i] = gid
    end
    push!(id_end, n)

    n_ids = length(unique_ids)


    best_loglik = -Inf
    best_model = nothing
    loglik = -Inf  # 避免未定义

    for s in 1:nstart
        success = true
        Random.seed!(1234 + s)
        coeffs = zeros(ngroups, degree + 1)
        variances = zeros(ngroups)
        posterior = zeros(n, ngroups)
        posterior_id = zeros(n_ids, ngroups)

        # === 初始化（对齐 R 包：sample(rep(1:ng, length=n_ids))）===
        # 1) 生成“尽量均衡”的随机初始分组（长度 = n_ids）
        z0 = repeat(collect(1:ngroups), ceil(Int, n_ids/ngroups))[1:n_ids]
        Random.shuffle!(z0)

        # 2) 把这个硬分配写成 posterior（0/1），并得到初始组比例 pi
        fill!(posterior, 0.0)
        fill!(posterior_id, 0.0)
        for g_id in 1:n_ids
            g0 = z0[g_id]
            posterior_id[g_id, g0] = 1.0
            r1 = id_start[g_id]
            r2 = id_end[g_id]
            @inbounds for i in r1:r2
                posterior[i, g0] = 1.0
            end
        end
        group_probs = vec(mean(posterior_id, dims=1))
        group_probs = clamp.(group_probs, 1e-12, 1.0)
        group_probs ./= sum(group_probs)

        # 3) 用这套硬分配先做一次加权回归，拿到初始 coeffs 和 variances
        for g in 1:ngroups
            coeffs[g, :] = robust_solve(X, y, posterior[:, g])
            residuals = y .- X * coeffs[g, :]
            denom = max(sum(posterior[:, g]), 1e-12)
            variances[g] = max(sum(posterior[:, g] .* residuals.^2) / denom, 1e-8)
        end

        # 4) 极小扰动：避免出现完全对称 -> posterior 全相等 -> which.max 全给第1组
        coeffs .+= 1e-6 .* randn(size(coeffs))


prev_loglik = -Inf

        for iter in 1:max_iter
            try
            # if iter > 1  # 第一次迭代使用初始填充值
            #     impute_missing!(y, X, posterior, coeffs, missing_mask)
            # end
#                 log2π = log(2π)

#                 for i in 1:n, g in 1:ngroups
#                     μ = dot(X[i, :], coeffs[g, :])
#                     σ² = max(variances[g], 1e-8)
#                     log_posterior[i, g] = log(max(group_probs[g], 1e-10)) -
#                         0.5 * (y[i] - μ)^2 / σ² - 0.5 * log(2π * σ²)
#                 end

           # 使用本地脚本的稳定计算方式
           fill!(posterior, 0.0)
           fill!(posterior_id, 0.0)

           loglik = 0.0
           log2π = log(2π)

           for g_id in 1:n_ids
               r1 = id_start[g_id]
               r2 = id_end[g_id]

               logp = Vector{Float64}(undef, ngroups)

               for g in 1:ngroups
                   σ² = max(variances[g], 1e-8)
                   invσ² = 1.0 / σ²
                   s = 0.0
                   for i in r1:r2
                       μ = dot(X[i, :], coeffs[g, :])
                       d = y[i] - μ
                       s += -0.5 * (d*d*invσ² + log(σ²) + log2π)
                   end
                   logp[g] = log(max(group_probs[g], 1e-12)) + s
               end

               m = maximum(logp)
               ex = exp.(logp .- m)
               denom = sum(ex)

               posterior_id[g_id, :] = ex ./ denom
               loglik += m + log(denom)

               # ★把这个人的 posterior 复制到他所有行
               for i in r1:r2
                   posterior[i, :] .= posterior_id[g_id, :]
               end
           end

                group_probs = vec(mean(posterior_id, dims=1))
                group_probs = clamp.(group_probs, 1e-12, 1.0)
                group_probs ./= sum(group_probs)

                for g in 1:ngroups
                    coeffs[g, :] = robust_solve(X, y, posterior[:, g])
                    residuals = y .- X * coeffs[g, :]
                    denom = max(sum(posterior[:, g]), 1e-12)
                    variances[g] = max(sum(posterior[:, g] .* residuals.^2) / denom, 1e-8)
                end
                # # === dropout 概率的极大似然更新 ===
                # for g in 1:ngroups
                #     num = sum(posterior[dropout .== 1, g])
                #     denom = sum(posterior[:, g])
                #     dropout_probs[g] = num / (denom + 1e-12)
                #     dropout_probs[g] = min(max(dropout_probs[g], 1e-4), 1-1e-4)  # 防止为0或1
                # end

                # unique_ids = unique(ids)
                # loglik = 0.0
                # for uid in unique_ids
                #     idx = findall(==(uid), ids)
                #     Xi = X[idx, :]
                #     yi = y[idx]
                #     joint_probs = zeros(ngroups)
                #     for g in 1:ngroups
                #         μ = Xi * coeffs[g, :]
                #         σ² = variances[g]
                #         logdens = sum(-0.5 * ((yi .- μ).^2 ./ σ² .+ log(2π * σ²)))
                #         # log_dropout_sum = 0.0
                #         # for k in 1:length(idx)
                #         #     drop_flag = dropout[idx[k]]
                #         #     log_dropout_sum += drop_flag == 1 ? log(dropout_probs[g] + 1e-12) : log(1 - dropout_probs[g] + 1e-12)
                #         # end
                #         joint_probs[g] = group_probs[g] * exp(logdens)
                #     end
                #     loglik += log(sum(joint_probs) + 1e-10)
                # end

                if iter > 1 && abs(loglik - prev_loglik) < tol * (abs(loglik) + 1)
                    break
                end
                prev_loglik = loglik

            catch e
                @warn "迭代 $iter (start=$s) 失败: $(sprint(showerror, e))"
                success = false
                break
            end
        end

        # 如果迭代过程中报错，则跳过该起点
        if !success
            continue
        end

        if isfinite(loglik) && loglik > best_loglik
            println("⭐ 模型更新：start=$s, loglik=$loglik > best_loglik=$best_loglik")
            k = ngroups * (degree + 1) + ngroups + (ngroups - 1)
            aic = -2 * loglik + 2 * k
            bic = -2 * loglik + k * log(n)   # ★和 R 的 nrow(data.imputed) 一致

            
assigned = map(i -> argmax(posterior_id[i, :]), 1:n_ids)

# ✅ 计算每组“硬分配”人数（按 ID）
group_counts = [count(==(g), assigned) for g in 1:ngroups]
group_props_hard = group_counts ./ n_ids

# ✅ 空组直接跳过（否则 APP/OCC 会出现 NaN，且模型等价于更少的组）
if any(==(0), group_counts)
    @warn "start=$s 出现空组（硬分配人数为 0）：group_counts=$(group_counts)。跳过该起点结果。"
    continue
end

# ✅ APP/OCC：用 ID 级 posterior_id 来算（不是行级 posterior）
app = Float64[]
occ = Float64[]
for g in 1:ngroups
    idx = findall(assigned .== g)   # 这些 idx 是“ID 的行号”
    post_g = posterior_id[idx, g]   # ★关键修复：必须用 posterior_id
    app_g = mean(post_g)
    odds_post = app_g / (1.0 - app_g + 1e-12)
    odds_prior = group_probs[g] / (1.0 - group_probs[g] + 1e-12)
    occ_g = odds_post / odds_prior
    push!(app, app_g)
    push!(occ, occ_g)
end
            best_model = TrajectoryModel(
                degree, ngroups, copy(coeffs), copy(variances),
                copy(group_probs), group_counts, group_props_hard,
                loglik, aic, bic, app, occ,
                # ✅ 新增关键字段（与本地一致）
                time_mean, time_std, scaling_method, scaling_params
            )

            best_loglik = loglik
            println("✅ 成功记录模型：start=$s, degree=$degree, groups=$ngroups, loglik=$loglik, AIC=$aic, BIC=$bic")
        end
    end

    if best_model === nothing
        @warn "run_gbtm_analysis 最终未更新模型，所有起点失败或 loglik 未提升"
        return nothing
    end

    return best_model
end

#####################################
# 模型选择函数
# ================================
function run_gbtm_model_selection(
    file_path::String,
    id_col::String,
    time_col::String,
    value_col::String;
    degrees::Vector{Int}=[1, 2, 3],
    ngroups_set::Vector{Int}=[2, 3, 4],
    nstart::Int=5,
    max_iter::Int=30,
    tol::Float64=1e-4,
    scaling_method::Symbol=:log
)
    results = []

    # 🧠 提前读取一次 CSV 用于后续 log(n) 计算
    df_summary = DataFrame(CSV.File(file_path; missingstring=["NA", "null"]))
    n_obs = nrow(df_summary)
    n_ids = length(unique(df_summary[!, id_col]))
    log_n = round(log(n_obs), digits=6)
    log_n_ids = round(log(n_ids), digits=6)

    for d in degrees, g in ngroups_set
        println("\n🟡 正在拟合模型：degree=$d, ngroups=$g")
        try
            model = run_gbtm_analysis(
                file_path, id_col, time_col, value_col;
                degree=d, ngroups=g, nstart=nstart, max_iter=max_iter, tol=tol,scaling_method=scaling_method
            )
            if model !== nothing
                push!(results, model)

                println("模型结果 (degree=$d, ngroups=$g): AIC=$(round(model.aic, digits=2)), BIC=$(round(model.bic, digits=2))")

                println("log(n_ids) = $log_n_ids, log(n) = $log_n")

                finite_app = filter(isfinite, model.app)
                mean_app = isempty(finite_app) ? NaN : round(mean(finite_app), digits=4)
                println("分类质量: APP=$mean_app, APP_by_group=$(round.(model.app, digits=4))")
                println("组大小比例（soft/先验 π）: $(round.(model.group_probs, digits=4))")
                println("组大小比例（hard/分配）: $(round.(model.group_props_hard, digits=4))")
            else
                println("⚠️ 模型拟合失败（返回 nothing）")
            end
        catch e
            @warn "degree=$d groups=$g 失败: $(sprint(showerror, e))"
        end
    end

    # 排序并返回
    sort!(results, by=x -> x.bic)
    return results
end




# ================================
# 打印模型摘要
# ================================
function print_model_summary(model::TrajectoryModel)
    println("\n" * "="^50)
    println("GBTM 模型摘要")
    println("="^50)
    println("多项式阶数: ", model.degree)
    println("组数: ", model.ngroups)
    println("对数似然值: ", round(model.loglik, digits=2))
    println("AIC: ", round(model.aic, digits=2))
    println("BIC: ", round(model.bic, digits=2))

    println("\n组概率:")
    for (g, p) in enumerate(model.group_probs)
        println("  组 $g: ", round(p, digits=4))
    end

println("\n组大小（硬分配，按ID）:")
for g in 1:model.ngroups
    println("  组 $g: ", model.group_counts[g], " 人 (", round(model.group_props_hard[g], digits=4), ")")
end


    println("\nAPP:")
    for (g, v) in enumerate(model.app)
        println("  组 $g: ", round(v, digits=4))
    end

    println("\nOCC:")
    for (g, v) in enumerate(model.occ)
        println("  组 $g: ", round(v, digits=4))
    end

    println("\n系数矩阵:")
    display(round.(model.coefficients, digits=4))

    println("\n方差估计:")
    display(round.(model.variances, digits=6))
end

# ================================
# 打印对比表格
# ================================
function print_model_comparison_table(results)
    println("\n📊 GBTM 模型比较表（按 BIC 升序排序）")
    println("| 模型 | degree | ngroups | LogLik | AIC | BIC | APPs | OCCs |")
    println("|------|--------|---------|--------|-----|-----|-------|-------|")
    for (i, m) in enumerate(results)
        loglik = round(m.loglik, digits=2)
        aic = round(m.aic, digits=2)
        bic = round(m.bic, digits=2)
        app_str = join(round.(m.app, digits=3), ", ")
        occ_str = join(round.(m.occ, digits=3), ", ")
        println("| $i | $(m.degree) | $(m.ngroups) | $loglik | $aic | $bic | $app_str | $occ_str |")
    end
end
# 导出轨迹数据函数（可视化用）

# 导出轨迹数据函数（用于把每个病人分配到轨迹组，方便后续按组画“真实观测值”）
# 输出为长表：id, time, value, assigned_group
function export_trajectory_data(
    model::TrajectoryModel,
    output_file::String,
    original_file::String,
    id_col::String,
    time_col::String,
    value_col::String;
    time_min::Real=0,
    time_max::Real=24
)
    df = DataFrame(CSV.File(original_file; missingstring=["NA", "null", ""]))
    df[!, id_col] = string.(df[!, id_col])
    sort!(df, [id_col, time_col])

    # 过滤时间范围（和你研究的 0~24 月一致；如果你要 0~18 就改参数）
    valid = (df[!, time_col] .>= time_min) .& (df[!, time_col] .<= time_max)
    df = df[valid, :]

    if nrow(df) == 0
        error("export_trajectory_data: 过滤 time_min/time_max 后没有数据行。")
    end

    # === 1) 按模型的 scaling_method 复现 y 的变换 ===
    y_raw = df[!, value_col]
    y_scaled = Vector{Union{Missing,Float64}}(undef, length(y_raw))

    if model.scaling_method == :log
        # 注意：这里假设你的 CSV 里 value_col 已经是严格正数（例如你已做 +1）
        for i in eachindex(y_raw)
            v = y_raw[i]
            if ismissing(v)
                y_scaled[i] = missing
            else
                vv = Float64(v)
                if vv <= 0
                    error("export_trajectory_data: value_col 出现非正值，但 scaling_method=:log。请先对原值做 +1 或改用别的变换。")
                end
                y_scaled[i] = log(vv)
            end
        end
    else
        # Z-score：按 ID 使用模型拟合时保存的 (μ, σ)
        gdf = groupby(df, id_col)
        for subdf in gdf
            uid = first(subdf[!, id_col])
            (μ, σ) = get(model.scaling_params, uid, (0.0, 1.0))
            σ = σ < 1e-6 ? 1.0 : σ
            idxs = parentindices(subdf)[1]
            for i in idxs
                v = y_raw[i]
                y_scaled[i] = ismissing(v) ? missing : (Float64(v) - μ) / σ
            end
        end
    end

    # === 2) 缺失值：用全局均值填充（与拟合函数一致） ===
    missing_mask = ismissing.(y_scaled)
    non_missing_vals = skipmissing(y_scaled)
    global_mean = isempty(non_missing_vals) ? 0.0 : mean(non_missing_vals)
    for i in eachindex(y_scaled)
        if ismissing(y_scaled[i])
            y_scaled[i] = global_mean
        end
    end
    y = Float64.(y_scaled)

    # === 3) 标准化时间 + 设计矩阵 ===
    time = Float64.(df[!, time_col])
    ids = df[!, id_col]
    std_time = (time .- model.time_mean) ./ model.time_std

    X = ones(length(time), model.degree + 1)
    for j in 1:model.degree
        X[:, j+1] .= std_time .^ j
    end

    # === 4) 构造 ID 段落索引（与拟合函数一致） ===
    n = length(y)
    id_index = Vector{Int}(undef, n)
    id_start = Int[]
    id_end = Int[]
    unique_ids = String[]

    cur = ids[1]
    push!(unique_ids, cur)
    push!(id_start, 1)
    gid = 1

    for i in 1:n
        if ids[i] != cur
            push!(id_end, i-1)
            cur = ids[i]
            gid += 1
            push!(unique_ids, cur)
            push!(id_start, i)
        end
        id_index[i] = gid
    end
    push!(id_end, n)

    n_ids = length(unique_ids)

    # === 5) 计算 ID 级 posterior，并做硬分配 ===
    posterior_id = zeros(n_ids, model.ngroups)
    log2π = log(2π)

    for g_id in 1:n_ids
        r1 = id_start[g_id]
        r2 = id_end[g_id]
        logp = Vector{Float64}(undef, model.ngroups)

        for g in 1:model.ngroups
            σ² = max(model.variances[g], 1e-8)
            invσ² = 1.0 / σ²
            s = 0.0
            for i in r1:r2
                μ = dot(X[i, :], model.coefficients[g, :])
                d = y[i] - μ
                s += -0.5 * (d*d*invσ² + log(σ²) + log2π)
            end
            logp[g] = log(max(model.group_probs[g], 1e-12)) + s
        end

        m = maximum(logp)
        ex = exp.(logp .- m)
        denom = sum(ex)
        posterior_id[g_id, :] = ex ./ denom
    end

    assigned = [argmax(posterior_id[i, :]) for i in 1:n_ids]

    # === 6) 把 ID 的分配结果映射回每一行（长表） ===
    assigned_group = [assigned[id_index[i]] for i in 1:n]

    out = DataFrame()
    out[!, Symbol(id_col)] = df[!, id_col]
    out[!, Symbol(time_col)] = df[!, time_col]
    out[!, Symbol(value_col)] = df[!, value_col]
    out[!, :assigned_group] = assigned_group

    CSV.write(output_file, out)
    println("✅ 成功导出轨迹数据至 $output_file")
    return out
end

function export_predicted_trajectories_zfy(
    model::TrajectoryModel,
    file_path::String
)
    # 获取所有ID的平均标准化参数
    all_μ = [p[1] for p in values(model.scaling_params)]
    all_σ = [p[2] for p in values(model.scaling_params)]
    avg_μ = mean(all_μ)
    avg_σ = mean(all_σ)

    # 定义时间点（0~24）；如需别的范围，建议改用 export_zfy_predictions 的 time_vals 参数
    time_vals = 0:24
    df_out = DataFrame(group=String[], time=Int[], zfy_hat=Float64[])

    for g in 1:model.ngroups
        # 计算标准化时间
        std_time = (time_vals .- model.time_mean) ./ model.time_std

        # 构建设计矩阵
        X = ones(length(time_vals), model.degree + 1)
        for j in 1:model.degree
            X[:, j+1] .= std_time .^ j
        end

        # 计算预测值（标准化空间）
        μ_vals = X * model.coefficients[g, :]

        # ✅ 逆变换到原始空间
        if model.scaling_method == :log
            zfy_vals = exp.(μ_vals)                # log 逆变换：exp(log_value)
        elseif model.scaling_method == :log_center
            zfy_vals = exp.(μ_vals .+ log(avg_μ))  # log_center 逆变换（保留原逻辑）
        else
            zfy_vals = μ_vals .* avg_σ .+ avg_μ    # Z-score 逆变换
        end

        # 限制预测范围
        zfy_vals = clamp.(zfy_vals, 0, 1e6)

        append!(df_out, DataFrame(
            group = fill("trajectory $g", length(time_vals)),
            time = time_vals,
            zfy_hat = zfy_vals
        ))
    end

    CSV.write(file_path, df_out)
    println("✅ 已导出轨迹预测数据（原始空间逆变换）至 $file_path")
end

function export_zfy_predictions(
    model::TrajectoryModel,
    file_path::String;
    time_vals::AbstractVector{<:Real}=0:24
)
    # 获取所有ID的平均标准化参数
    all_μ = [p[1] for p in values(model.scaling_params)]
    all_σ = [p[2] for p in values(model.scaling_params)]
    avg_μ = mean(all_μ)
    avg_σ = mean(all_σ)

    df_out = DataFrame(group=String[], time=Int[], zfy_hat=Float64[])

    for g in 1:model.ngroups
        # 计算标准化时间
        std_time = (time_vals .- model.time_mean) ./ model.time_std

        # 构建设计矩阵
        X = ones(length(time_vals), model.degree + 1)
        for j in 1:model.degree
            X[:, j+1] .= std_time .^ j
        end

        # 计算预测值（标准化空间）
        μ_vals = X * model.coefficients[g, :]

        # ✅ 逆变换到原始空间
        if model.scaling_method == :log
            zfy_vals = exp.(μ_vals)                # log 逆变换：exp(log_value)
        elseif model.scaling_method == :log_center
            zfy_vals = exp.(μ_vals .+ log(avg_μ))  # log_center 逆变换（保留原逻辑）
        else
            zfy_vals = μ_vals .* avg_σ .+ avg_μ    # Z-score 逆变换
        end

        # 限制预测范围
        zfy_vals = clamp.(zfy_vals, 0, 1e6)

        append!(df_out, DataFrame(
            group = fill("trajectory $g", length(time_vals)),
            time = time_vals,
            zfy_hat = zfy_vals
        ))
    end

    CSV.write(file_path, df_out)
    println("✅ zfy 原值轨迹导出成功：$file_path")
end
# 新增函数：导出标准化空间的轨迹预测（匹配本地版逻辑）
function export_standardized_trajectories(
    model::TrajectoryModel,
    time_points::AbstractVector{<:Real},
    output_file::String
)
    time_points = Float64.(collect(time_points))
    # 标准化时间
    std_time = (time_points .- model.time_mean) ./ model.time_std

    # 构建设计矩阵
    X = ones(length(time_points), model.degree + 1)
    for j in 1:model.degree
        X[:, j+1] .= std_time .^ j
    end

    df_out = DataFrame(
        group = String[],
        time = Float64[],
        mean_pred = Float64[],
        lower_bound = Float64[],
        upper_bound = Float64[]
    )

    # ✅ 关键修复：避免使用 Distributions 包
    # 95% 置信区间对应的 z 值 (1.96)
    z_value = 1.96

    for g in 1:model.ngroups
        # 计算预测值（标准化空间）
        μ_vals = X * model.coefficients[g, :]
        se = sqrt(model.variances[g])

        # 直接使用标准化值
        mean_pred = μ_vals
        lower_bound = μ_vals .- z_value * se
        upper_bound = μ_vals .+ z_value * se

        # 添加到输出DataFrame
        group_name = "trajectory $g"
        group_df = DataFrame(
            group = fill(group_name, length(time_points)),
            time = time_points,
            mean_pred = mean_pred,
            lower_bound = lower_bound,
            upper_bound = upper_bound
        )
        append!(df_out, group_df)
    end

    CSV.write(output_file, df_out)
    println("✅ 标准化空间轨迹数据导出成功: $output_file")
    return df_out
end
# 新函数：导出符合文献标准的对数空间轨迹
# 修改函数签名，使用完全通用的类型
function export_id_posteriors(
    model::TrajectoryModel,
    output_file::String,
    original_file::String,
    id_col::String,
    time_col::String,
    value_col::String;
    time_min::Union{Nothing,Real}=nothing,
    time_max::Union{Nothing,Real}=nothing
)
    df = DataFrame(CSV.File(original_file; missingstring=["NA", "null", ""]))
    df[!, id_col] = string.(df[!, id_col])
    sort!(df, [id_col, time_col])

    # 自动时间范围
    tmin = isnothing(time_min) ? minimum(Float64.(df[!, time_col])) : Float64(time_min)
    tmax = isnothing(time_max) ? maximum(Float64.(df[!, time_col])) : Float64(time_max)

    valid = (Float64.(df[!, time_col]) .>= tmin) .& (Float64.(df[!, time_col]) .<= tmax)
    df = df[valid, :]
    if nrow(df) == 0
        error("export_id_posteriors: 过滤 time_min/time_max 后没有数据行。")
    end

    # === 1) 复现 y 的变换（与拟合一致）===
    y_raw = df[!, value_col]
    y_scaled = Vector{Union{Missing,Float64}}(undef, length(y_raw))

    if model.scaling_method == :log
        for i in eachindex(y_raw)
            v = y_raw[i]
            if ismissing(v)
                y_scaled[i] = missing
            else
                vv = Float64(v)
                if vv <= 0
                    error("export_id_posteriors: value_col 出现非正值，但 scaling_method=:log。请先对原值做 +1 或改用别的变换。")
                end
                y_scaled[i] = log(vv)
            end
        end
    else
        # Z-score（如你以后用到）：按 ID 使用模型保存的 (μ, σ)
        gdf = groupby(df, id_col)
        for subdf in gdf
            uid = first(subdf[!, id_col])
            (μ, σ) = get(model.scaling_params, uid, (0.0, 1.0))
            σ = σ < 1e-6 ? 1.0 : σ
            idxs = parentindices(subdf)[1]
            for i in idxs
                v = y_raw[i]
                y_scaled[i] = ismissing(v) ? missing : (Float64(v) - μ) / σ
            end
        end
    end

    # === 2) 缺失填充（与拟合一致）===
    non_missing_vals = skipmissing(y_scaled)
    global_mean = isempty(non_missing_vals) ? 0.0 : mean(non_missing_vals)
    for i in eachindex(y_scaled)
        if ismissing(y_scaled[i])
            y_scaled[i] = global_mean
        end
    end
    y = Float64.(y_scaled)

    # === 3) 标准化时间 + 设计矩阵 ===
    time = Float64.(df[!, time_col])
    ids = df[!, id_col]
    std_time = (time .- model.time_mean) ./ model.time_std

    X = ones(length(time), model.degree + 1)
    for j in 1:model.degree
        X[:, j+1] .= std_time .^ j
    end

    # === 4) ID 段落索引 ===
    n = length(y)
    id_start = Int[]
    id_end = Int[]
    unique_ids = String[]

    cur = ids[1]
    push!(unique_ids, cur)
    push!(id_start, 1)

    for i in 2:n
        if ids[i] != cur
            push!(id_end, i-1)
            cur = ids[i]
            push!(unique_ids, cur)
            push!(id_start, i)
        end
    end
    push!(id_end, n)

    n_ids = length(unique_ids)

    # === 5) 计算 posterior_id ===
    posterior_id = zeros(n_ids, model.ngroups)
    log2π = log(2π)

    for g_id in 1:n_ids
        r1 = id_start[g_id]
        r2 = id_end[g_id]
        logp = Vector{Float64}(undef, model.ngroups)

        for g in 1:model.ngroups
            σ² = max(model.variances[g], 1e-8)
            invσ² = 1.0 / σ²
            s = 0.0
            for i in r1:r2
                μ = dot(X[i, :], model.coefficients[g, :])
                d = y[i] - μ
                s += -0.5 * (d*d*invσ² + log(σ²) + log2π)
            end
            logp[g] = log(max(model.group_probs[g], 1e-12)) + s
        end

        m = maximum(logp)
        ex = exp.(logp .- m)
        denom = sum(ex)
        posterior_id[g_id, :] = ex ./ denom
    end

    assigned = [argmax(posterior_id[i, :]) for i in 1:n_ids]
    max_post = [maximum(posterior_id[i, :]) for i in 1:n_ids]

    out = DataFrame()
    out[!, Symbol(id_col)] = unique_ids
    out[!, :assigned_group] = assigned
    out[!, :max_posterior] = max_post
    for g in 1:model.ngroups
        out[!, Symbol("p" * string(g))] = posterior_id[:, g]
    end

    CSV.write(output_file, out)
    println("✅ 已导出 ID 级 posterior/分组结果: $output_file")
    return out
end

function export_log_trajectories(model::TrajectoryModel, time_vals::Vector{<:Real}, output_file::String;
                                offset::Real=1.0, z_value::Real=1.96)
    # time_vals 用 Float64，避免 Int/Float 混合
    time_vals = Float64.(collect(time_vals))

    # 标准化时间
    std_times = (time_vals .- model.time_mean) ./ model.time_std

    # 设计矩阵（所有组共用同一份 X）
    X = ones(length(std_times), model.degree+1)
    for j in 1:model.degree
        X[:, j+1] .= std_times .^ j
    end

    df_out = DataFrame(
        group_id = Int[],
        group = String[],
        time = Float64[],
        log_mean = Float64[],
        log_lower = Float64[],
        log_upper = Float64[],
        sd_log = Float64[],
        pi_soft = Float64[],
        y_median = Float64[],
        y_mean = Float64[],
        y_lower = Float64[],
        y_upper = Float64[]
    )

    for g in 1:model.ngroups
        log_mean = X * model.coefficients[g, :]
        sd = sqrt(model.variances[g])

        # ⚠️ 这里的区间是“点位预测区间”的近似（用组内残差 SD）
        log_lower = log_mean .- z_value * sd
        log_upper = log_mean .+ z_value * sd

        # === 原始尺度（假设你做的是 log(费用 + offset)）===
        y_median = exp.(log_mean) .- offset
        y_mean   = exp.(log_mean .+ 0.5 * sd^2) .- offset  # log-normal 的期望
        y_lower  = exp.(log_lower) .- offset
        y_upper  = exp.(log_upper) .- offset

        # 防止数值上出现 -0.0000
        y_median = max.(y_median, 0.0)
        y_mean   = max.(y_mean, 0.0)
        y_lower  = max.(y_lower, 0.0)
        y_upper  = max.(y_upper, 0.0)

        nT = length(time_vals)
        group_df = DataFrame(
            group_id = fill(g, nT),
            group = fill("trajectory $g", nT),
            time = time_vals,
            log_mean = log_mean,
            log_lower = log_lower,
            log_upper = log_upper,
            sd_log = fill(sd, nT),
            pi_soft = fill(model.group_probs[g], nT),
            y_median = y_median,
            y_mean = y_mean,
            y_lower = y_lower,
            y_upper = y_upper
        )
        append!(df_out, group_df)
    end

    CSV.write(output_file, df_out)
    println("✅ 轨迹导出成功(含log+原值+区间): $output_file")
    return df_out
end
end # module
