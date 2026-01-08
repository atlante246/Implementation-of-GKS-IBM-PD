using DelimitedFiles, Plots

A = []

push!(A, readdlm("./output/output1.txt"))
push!(A, readdlm("./output/output2.txt"))
push!(A, readdlm("./output/output4.txt"))
push!(A, readdlm("./output/output8.txt"))
push!(A, readdlm("./output/output16.txt"))

B = fill(0.0, 3, 5)

for j in 1:5
    B[1, j] = sum(A[j][1, 2:end] .+ A[j][3, 2:end]) / 9
    B[2, j] = sum(A[j][2, 2:end]) / 9
    B[3, j] = sum(A[j][4, 2:end]) / 9
end

p = plot([1, 2, 4, 8, 16], [1, 2, 4, 8, 16]; ratio=:equal, xlim=(1,20), ylim=(1,20), xscale=:log2, yscale=:log2)

# i = 1
# scatter!([1, 2, 4, 8, 16], B[i, 1] ./ B[i, :])

scatter!([1, 2, 4, 8, 16], B[1, 1] ./ B[1, :], label="IBM")
scatter!([1, 2, 4, 8, 16], B[2, 1] ./ B[2, :], label="GKS")
scatter!([1, 2, 4, 8, 16], B[3, 1] ./ B[3, :], label="PD")

# for i in 1:3
#     scatter!([1, 2, 4, 8, 16], B[i, 1] ./ B[i, :])
# end

display(p)

