{ lib, stdenvNoCC, fetchurl }:

let
  # Pinned revision of the community GGUF conversion.  The files are
  # downloaded at build time, so running the result never touches the network.
  rev = "5456e4ab01c7bec56a28f9dd7d6097adfde5d811";
  base = "https://huggingface.co/Xylolabs/Unlimited-SVG-GGUF/resolve/${rev}";

  model = fetchurl {
    name = "Unlimited-SVG-Q5_K_M.gguf";
    url = "${base}/Unlimited-SVG-Q5_K_M.gguf";
    hash = "sha256-nw+si6vR8I72/sUOePXX09HbxA8vOPLeKjVOq10gz9k=";
  };

  mmproj = fetchurl {
    name = "mmproj-Unlimited-SVG-BF16.gguf";
    url = "${base}/mmproj-Unlimited-SVG-BF16.gguf";
    hash = "sha256-stvds3fg2llRLkcfpHhRsNqKTmhL4IiiB5FGslJ4Mdg=";
  };
in
stdenvNoCC.mkDerivation {
  pname = "unlimited-svg-gguf";
  version = "2026-12-07";

  dontUnpack = true;

  buildCommand = ''
    set -euo pipefail
    mkdir -p "$out"
    ln -s ${model} "$out/Unlimited-SVG-Q5_K_M.gguf"
    ln -s ${mmproj} "$out/mmproj-Unlimited-SVG-BF16.gguf"
  '';

  meta = with lib; {
    description = "Quantized Unlimited-SVG weights for llama.cpp (fetched at build time)";
    homepage = "https://huggingface.co/Xylolabs/Unlimited-SVG-GGUF";
    license = licenses.mit;
    platforms = platforms.linux;
  };
}
