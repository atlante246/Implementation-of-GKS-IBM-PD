using LinearAlgebra, KitBase

function is_point_on_line_segment(p::Vector{Float64}, p1::Vector{Float64}, p2::Vector{Float64})::Bool
    x, y = p
    x1, y1 = p1
    x2, y2 = p2
    
    if p1 == p2
        return p == p1
    end

    # 计算向量叉积
    cross_product = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
    
    # 判断是否在直线上
    if cross_product != 0
        return false
    end
    
    # 判断点是否在端点之间
    if min(x1, x2) <= x <= max(x1, x2) && min(y1, y2) <= y <= max(y1, y2)
        return true
    else
        return false
    end
end

function is_point_in_polygon(point::Vector{Float64}, polygon::Vector{Vector{Float64}})
    x, y = point

    n = length(polygon)
    inside = false

    for i in 1:n
        x1, y1 = polygon[i]
        x2, y2 = polygon[mod1(i + 1, n)]
        
        if is_point_on_line_segment(point, polygon[i], polygon[mod1(i + 1, n)])
            return true
        end

        # 检查边是否跨越射线
        if ((y1 > y) != (y2 > y)) && (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1)
            inside = !inside
        end
    end
    
    return inside
end

function is_point_inside(poly_vertices::Vector{Vector{Float64}}, inside_point::Vector{Float64}, outside_point::Vector{Float64})
    s2 = LineSegment(inside_point, outside_point)

    n = size(poly_vertices, 1)

    for i in 1:n
        s1 = LineSegment(poly_vertices[i], poly_vertices[mod1(i+1, n)])
        if do_intersect(s1, s2)
            return true
        end

    end

    return false
end

function nearest_boundary(boundary::Vector{Vector{Float64}}, point::Vector{Float64})

    x, y = point
    n = size(boundary, 1)

    min_dis = Inf
    min_ids = 0

    for i in axes(boundary, 1)
        x1, y1 = boundary[i]
        dis = (x - x1)^2 + (y - y1)^2
        if dis < min_dis
            min_dis = dis
            min_ids = i
        end
    end

    x1, y1 = boundary[mod1(min_ids - 1, n)]
    left_dis = (x1 - x)^2 + (y1 - y)^2

    x1, y1 = boundary[mod1(min_ids + 1, n)]
    right_dis = (x1 - x)^2 + (y1 - y)^2

    if left_dis < right_dis
        return (mod1(min_ids - 1,n), min_ids)
    else
        return (min_ids, mod1(min_ids + 1, n))
    end
end

# 计算p关于直线p1p2的垂足
function foot(p::Vector{Float64}, p1::Vector{Float64}, p2::Vector{Float64})
    # 向量 A 和 B
    A = p2 .- p1
    B = p .- p1

    # 计算 t
    t = dot(A, B) / dot(A, A)

    # 计算垂足点
    foot = p1 .+ t .* A
    
    return foot
end

function normal_vector(p1::Vector{Float64}, p2::Vector{Float64}; clockwise::Bool=true)
    # 计算方向向量
    dx = p2[1] - p1[1]
    dy = p2[2] - p1[2]

    len = sqrt(dx^2 + dy^2)

    # 计算法向量
    if clockwise
        # 顺时针方向
        nx = dy / len
        ny = -dx / len
    else
        # 逆时针方向
        nx = -dy / len
        ny = dx / len
    end

    return [nx, ny]
end

function temperature_interpolation(p::Vector{Float64}, p1::Vector{Float64}, t1::Float64, p2::Vector{Float64}, t2::Float64)
    x, y = p
    x1, y1 = p1
    x2, y2 = p2
    
    # Calculate squared length of segment p1p2
    L2 = (x2 - x1)^2 + (y2 - y1)^2
    
    # Calculate vectors from p to p1 and p2
    v1 = [x - x1, y - y1]
    v2 = [x2 - x1, y2 - y1]
    
    # Calculate parameter t
    t = dot(v1, v2) / L2
    
    # Interpolate temperature
    t_interp = t1 + t * (t2 - t1)
    
    return t_interp
end

function reflect_vector(a::Vector{Float64}, n::Vector{Float64})
    n_norm = norm(n)
    n_unit = n / n_norm
    a_parallel = dot(a, n_unit) * n_unit
    a_perpendicular = a - a_parallel
    b = -a_parallel + a_perpendicular
    return b
end

# 定义一个递归删除目录下所有文件的函数
function recursive_delete_files(dir::String)
    for entry in readdir(dir, join=true)
        if isdir(entry)
            recursive_delete_files(entry)
            rm(entry)
        else
            rm(entry)
        end
    end
end