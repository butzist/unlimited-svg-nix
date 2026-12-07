{ lib, buildPythonPackage, fetchurl, numpy, packaging, psutil, pyyaml, torch, huggingface-hub, safetensors }:

buildPythonPackage rec {
  pname = "accelerate";
  version = "1.16.0";
  format = "wheel";

  src = fetchurl {
    url = "https://files.pythonhosted.org/packages/29/8e/d77aa769cf76472ede10e73e5c27ed22587ff12091fdd7408bc390f41af7/accelerate-1.16.0-py3-none-any.whl";
    sha256 = "180885b6d7b05a19dc2dd6f722c5ce930f615e81e9e5f79d3ca910ddb9e6859e";
  };

  dependencies = [
    numpy
    packaging
    psutil
    pyyaml
    torch
    huggingface-hub
    safetensors
  ];

  doCheck = false;
  pythonImportsCheck = [ "accelerate" ];

  meta = with lib; {
    description = "A simple way to train and use PyTorch models with multi-GPU, TPU, mixed-precision";
    homepage = "https://huggingface.co/docs/accelerate";
    license = licenses.asl20;
    platforms = platforms.linux;
  };
}
