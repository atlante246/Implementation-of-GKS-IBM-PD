using LinearAlgebra
using NearestNeighbors

# 定义 Point 类型 
mutable struct Point
    x::Float64
    y::Float64
    index::Int
end

# 从矩阵中提取点集，并保留索引
function extract_points(matrix::Matrix{Float64}, unsorted_ids::Vector{Int})
    n = size(matrix, 2)
    points = Vector{Point}(undef, n)
    for i in 1:n
        points[i] = Point(matrix[1, i], matrix[2, i], unsorted_ids[i])
    end
    return points
end

#= 选择最左下角的起始点
function find_starting_point(points::Vector{Point})
    start_p= argmin(p -> p.x + p.y * 1e-6, points)
    return start_p
end

function find_starting_point(pos::Matrix{Float64}, boundary::Vector{Int})::Point
    for i in axes(pos, 2)
        # 检查 i 是否在 boundary 中
        if !(i in boundary)
            count_row1 = count(x -> abs(x - pos[1, i]) < 1e-9, pos[1, boundary])
            count_row2 = count(x -> abs(x - pos[2, i]) < 1e-9, pos[2, boundary])
            if count_row1 < 20 && count_row2 < 20
                println("Get one start point")
                start_p = Point(pos[1, i], pos[2, i], i)
                return start_p
            end
        end
    end
    # 如果没有找到符合条件的起始点，抛出错误
    throw(ErrorException("No starting point found"))
end
=#

 #
function find_starting_point(pos::Matrix{Float64}, Δx::Float64)::Point
    min_x = minimum(pos[1,:])
    max_x = maximum(pos[1,:])
    min_y = minimum(pos[2,:])
    max_y = maximum(pos[2,:])   
    cen_x = (min_x + max_x) / 2 
    cen_y = (min_y + max_y) / 2 
   
    if any(x -> abs(x - cen_x) < 1e-6, pos[1, :])
        cen_x += 0.34Δx
    end
    if any(x -> abs(x - cen_y) < 1e-6, pos[2, :])
        cen_y += 0.34Δx
    end    
    
    start_p = Point(cen_x, cen_y, 1)
    return start_p            
end
#

# 计算相对于起始点的极角
function angle_to_point(start::Point, p::Point)::Float64
    if abs(p.x - start.x) < 1e-9
        if (p.y - start.y) > 0
            angle = π/2
        else
            angle = -π/2
        end
    else
        angle = atan(p.y - start.y, p.x - start.x)
    end
    return angle
end

# 按极角排序，处理极角相同的情况
function sort_points_by_angle(points::Vector{Point}, angles::Vector{Float64})::Vector{Point}
    sorted_indices = sortperm(angles)
    sorted_points = points[sorted_indices]
    return sorted_points
end

#找到边界点，未排序，包含内部孔边界
function find_boundary(pos::Matrix, Δx::Float64)
    boundary = Vector{Int64}()
    balltree = BallTree(pos)
    for i in axes(pos,2)
        neigh_idxs_with_i = inrange(balltree, view(pos, :, i), 1.1Δx)
        neigh_idxs = filter(x -> x != i, neigh_idxs_with_i)
        if size(neigh_idxs, 1) < 4
            push!(boundary, i)                
        end
    end
    return boundary
end
# 主函数，输出坐标，索引
function boundary(pos::Matrix{Float64}, Δx::Float64)::Vector{Int64}
    unsorted_ids = find_boundary(pos, Δx)
    points = extract_points(pos[:, unsorted_ids], unsorted_ids)
    start_point = find_starting_point(pos, Δx) #, unsorted_ids
    angles = [angle_to_point(start_point, points[i]) for i in 1:length(points)]
    boundary_points = sort_points_by_angle(points, angles)
    boundary_indices = [p.index for p in boundary_points]        
    return boundary_indices
end









