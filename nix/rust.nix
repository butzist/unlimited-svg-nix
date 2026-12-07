{
  lib,
  stdenv,
  rustPlatform,
  fetchurl,
  cmake,
  gnumake,
  pkg-config,
  makeWrapper,
  patchelf,
  symlinkJoin,
  cudaPackages,
  llvmPackages,
  gguf,
}:

let
  # Only the CUDA libraries the binary links against directly.  The full
  # cudatoolkit is needed to build llama.cpp, but pointing the runtime rpath at
  # it would drag nvcc, cuSOLVER, cuFFT, cuSPARSE, gdb, ... (~3 GiB) into the
  # runtime closure.
  cudaRuntime = symlinkJoin {
    name = "cuda-runtime";
    paths = [
      cudaPackages.cuda_cudart
      cudaPackages.libcublas.lib
    ];
  };
  # Xylolabs' GGUF conversion is built for this exact llama.cpp commit plus the
  # patch that teaches mtmd about the "unlimitedsvg" projector type.
  llamaRev = "ce94c097bc2e6d8023728ce9f85de8247264d8b7";
  llamaSrc = builtins.fetchTarball {
    url = "https://github.com/ggml-org/llama.cpp/archive/${llamaRev}.tar.gz";
    sha256 = "sha256-62hw5Gf6Hrp5CgHFLT7fsCvBltilBXPNHhw+mSbOLng=";
  };

  cargoVendor = rustPlatform.fetchCargoVendor {
    src = ../rust;
    name = "unlimited-svg-rs-vendor";
    hash = "sha256-toFksoaiR4bx9LrgPs1zvkVqnIm+WpSnRcuBvV4EGno=";
  };

  # The crates.io release of llama-cpp-2 vendors an older llama.cpp and its
  # Rust wrapper targets that API.  Swap in the pinned llama.cpp tree and
  # forward-port the handful of renamed functions the wrapper calls.
  patchedVendor = stdenv.mkDerivation {
    pname = "unlimited-svg-rs-vendor-patched";
    version = "0.1.0";

    dontUnpack = true;

    buildPhase = ''
      runHook preBuild
      cp -a ${cargoVendor} $out
      chmod -R u+w $out

      sys=$(find $out -type d -name 'llama-cpp-sys-2-*' | head -n1)
      lcpp=$(find $out -type d -name 'llama-cpp-2-*' | head -n1)
      if [ -z "$sys" ] || [ -z "$lcpp" ]; then
        echo "could not locate the llama-cpp crates in the vendor directory" >&2
        exit 1
      fi

      rm -rf "$sys/llama.cpp"
      cp -a ${llamaSrc} "$sys/llama.cpp"
      chmod -R u+w "$sys/llama.cpp"
      (cd "$sys/llama.cpp" && patch -p1 < ${./llama.cpp-unlimited-svg.patch})
      (cd "$sys" && patch -p1 < ${./llama-cpp-sys-2-cuda13.patch})
      (cd "$lcpp" && patch -p1 < ${./llama-cpp-2-ce94.patch})
      runHook postBuild
    '';

    installPhase = "true";
  };
in
rustPlatform.buildRustPackage {
  pname = "unlimited-svg-rs";
  version = "0.1.0";

  src = ../rust;
  cargoDeps = patchedVendor;

  nativeBuildInputs = [
    cmake
    gnumake
    pkg-config
    makeWrapper
    llvmPackages.libclang
    rustPlatform.bindgenHook
    patchelf
    cudaPackages.cudatoolkit
  ];
  buildInputs = [ cudaPackages.cuda_cudart ];

  env = {
    LIBCLANG_PATH = "${llvmPackages.libclang.lib}/lib";
    CUDA_PATH = "${cudaPackages.cudatoolkit}";
    CUDAToolkit_ROOT = "${cudaPackages.cudatoolkit}";
    CMAKE_CUDA_ARCHITECTURES = "120";
    CUDAHOSTCXX = "${stdenv.cc}/bin/c++";
    GGML_CUDA = "ON";
    # FindCUDAToolkit locates nvcc's own include directory, which does not
    # contain the cuBLAS headers; point nvcc at the merged toolkit as well.
    NVCC_PREPEND_FLAGS = "-I${cudaPackages.cudatoolkit}/include";
  };

  # Tests would need the model and a GPU.
  doCheck = false;

  postInstall = ''
    wrapProgram $out/bin/unlimited-svg-rs \
      --set-default UNLIMITED_SVG_GGUF_MODEL ${gguf}/Unlimited-SVG-Q5_K_M.gguf \
      --set-default UNLIMITED_SVG_GGUF_MMPROJ ${gguf}/mmproj-Unlimited-SVG-BF16.gguf

    # Replace the full CUDA toolkit in the rpath with the minimal runtime,
    # keeping the driver and libc/gcc entries added by the Nix toolchain.
    wrapped="$out/bin/.unlimited-svg-rs-wrapped"
    old_rpath="$(patchelf --print-rpath "$wrapped")"
    new_rpath="$(echo "$old_rpath" | tr ':' '\n' \
      | sed "s|^${cudaPackages.cudatoolkit}/lib$|${cudaRuntime}/lib|" \
      | paste -sd: -)"
    patchelf --set-rpath "$new_rpath" "$wrapped"
  '';

  meta = with lib; {
    description = "Convert raster images to editable SVGs with Baidu Unlimited-SVG (GGUF / llama.cpp)";
    homepage = "https://huggingface.co/baidu/Unlimited-SVG";
    license = licenses.mit;
    platforms = [ "x86_64-linux" ];
    mainProgram = "unlimited-svg-rs";
  };
}
