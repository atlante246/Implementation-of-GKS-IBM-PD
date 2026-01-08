struct LineSegment
    p1::Vector{Float64}
    p2::Vector{Float64}
end

# 用于判断三个点的相对方向（顺时针、逆时针或共线）。
function orientation(p1::Vector{Float64}, p2::Vector{Float64}, p3::Vector{Float64})
    val = (p2[2] - p1[2]) * (p3[1] - p2[1]) - (p2[1] - p1[1]) * (p3[2] - p2[2])
    if val == 0
        return 0  # collinear
    elseif val > 0
        return 1  # clockwise
    else
        return 2  # counterclockwise
    end
end

# 用于判断一个点是否在一条线段上。
function on_segment(p::Vector{Float64}, q::Vector{Float64}, r::Vector{Float64})
    if q[1] <= max(p[1], r[1]) && q[1] >= min(p[1], r[1]) && q[2] <= max(p[2], r[2]) && q[2] >= min(p[2], r[2])
        return true
    end
    return false
end

# 用于判断两条线段是否相交。
function do_intersect(s1::LineSegment, s2::LineSegment)::Bool
    p1, q1 = s1.p1, s1.p2
    p2, q2 = s2.p1, s2.p2

    o1 = orientation(p1, q1, p2)
    o2 = orientation(p1, q1, q2)
    o3 = orientation(p2, q2, p1)
    o4 = orientation(p2, q2, q1)

    if o1 != o2 && o3 != o4
        return true
    end

    if o1 == 0 && on_segment(p1, p2, q1)
        return true
    end

    if o2 == 0 && on_segment(p1, q2, q1)
        return true
    end

    if o3 == 0 && on_segment(p2, p1, q2)
        return true
    end

    if o4 == 0 && on_segment(p2, q1, q2)
        return true
    end

    return false
end

function do_intersect(poly_vertices::Vector{Vector{Float64}}, inside_point::Vector{Float64}, outside_point::Vector{Float64})
    
    s2 = LineSegment(inside_point, outside_point)

    n = size(poly_vertices, 1)

    for i in 1:n
        s1 = LineSegment(poly_vertices[i], poly_vertices[mod1(i+1, n)])
        if do_intersect(s1, s2)
            return i, mod1(i+1, n)
        end

    end

    error("$(inside_point) 和 $(outside_point) 在多边形同一侧")
end