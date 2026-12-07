{ lib, stdenv, buildPythonPackage, fetchurl, autoPatchelfHook, huggingface-hub, zlib }:

buildPythonPackage rec {
  pname = "tokenizers";
  version = "0.20.3";
  format = "wheel";

  src = fetchurl {
    url = "https://files.pythonhosted.org/packages/9e/65/c83cb3545a65a9eaa2e13b22c93d5e00bd7624b354a44adbdc93d5d9bd91/tokenizers-0.20.3-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl";
    sha256 = "f2b7cb962564785a83dafbba0144ecb7f579f1d57d8c406cdaa7f32fe32f18ad";
  };

  nativeBuildInputs = [ autoPatchelfHook ];
  buildInputs = [
    stdenv.cc.cc.lib
    zlib
  ];

  dependencies = [ huggingface-hub ];

  doCheck = false;
  pythonImportsCheck = [ "tokenizers" ];

  meta = with lib; {
    description = "Fast tokenizers optimized for research and production";
    homepage = "https://github.com/huggingface/tokenizers";
    license = licenses.asl20;
    platforms = [ "x86_64-linux" ];
  };
}
