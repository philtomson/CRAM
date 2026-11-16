"""
Backends, device transfer, a counter-based random generator and the `.npy`/`.npz` readers.
"""

"""
    backend_from_name(name) -> KernelAbstractions backend

`"cpu"` gives `CPU()`. `"amdgpu"` loads AMDGPU.jl (it must be installed in the active environment) and gives its
`ROCBackend()`. Loading is deferred so that CPU runs never touch the GPU.
"""
function backend_from_name(name::AbstractString)
    n = lowercase(name)
    n == "cpu" && return CPU()
    if n in ("amdgpu", "rocm", "gpu")
        mod = Base.require(Main, :AMDGPU)
        return Base.invokelatest(getproperty(mod, :ROCBackend))
    end
    error("unknown backend $(repr(name)); use \"cpu\" or \"amdgpu\"")
end

"Copy a host array to the backend (a plain `copy` on the CPU)."
function todevice(backend, x::AbstractArray)
    a = KA.allocate(backend, eltype(x), size(x))
    copyto!(a, x isa DenseArray ? x : Array(x))   # a BitArray or a view must be dense before it is copied
    return a
end

"Copy any array to a host `Array`."
tohost(x::AbstractArray) = Array(x)

# ------------------------------------------------------------------------------------------ random numbers
# A SplitMix64-style hash. u = urand(seed, a, b, c) is a Float32 strictly inside (0, 1). The key (a, b, c) is
# (chain or maze, move, stream), so no state is kept and the CPU and GPU draw the same numbers.
@inline function mix64(x::UInt64)
    x = (x ⊻ (x >> 30)) * 0xbf58476d1ce4e5b9
    x = (x ⊻ (x >> 27)) * 0x94d049bb133111eb
    return x ⊻ (x >> 31)
end

@inline function urand(seed::UInt64, a::Integer, b::Integer, c::Integer)
    x = mix64(seed + 0x9e3779b97f4a7c15 * (UInt64(a) + 0x1))
    x = mix64(x ⊻ (UInt64(b) * 0xd6e8feb86659fd93 + 0x632be59bd9b4e019))
    x = mix64(x + UInt64(c) * 0xa0761d6478bd642f)
    return (Float32(x >> 40) + 0.5f0) * (1.0f0 / 16777216.0f0)
end

# ------------------------------------------------------------------------------------------ data files
"""
    read_npy_matrix(path_or_array, ncols_expected) -> Matrix with items along dim 2 and `ncols_expected` along dim 1

NPZ.jl hands back a C-order (rows = items) numpy array with its dimensions reversed. This accepts either orientation
and returns (cells, items), so that a column is one puzzle or maze.
"""
function as_cells_by_items(a::AbstractMatrix, cells::Int)
    if size(a, 1) == cells
        return Matrix(a)
    elseif size(a, 2) == cells
        return Matrix(permutedims(a))
    end
    error("no dimension of size $(size(a)) equals the expected $cells cells")
end

"Write a minimal JSON file through a temporary file, so that an interrupted write leaves no partial file."
function dump_json(obj, path::AbstractString)
    mkpath(dirname(abspath(path)))
    tmp = path * ".tmp"
    open(tmp, "w") do io
        JSON3.pretty(io, obj)
    end
    mv(tmp, path; force=true)
    return path
end
