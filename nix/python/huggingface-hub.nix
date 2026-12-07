{ lib, buildPythonPackage, fetchurl, filelock, fsspec, packaging, pyyaml, requests, tqdm, typing-extensions }:

buildPythonPackage rec {
  pname = "huggingface-hub";
  version = "0.36.0";
  format = "wheel";

  src = fetchurl {
    url = "https://files.pythonhosted.org/packages/cb/bd/1a875e0d592d447cbc02805fd3fe0f497714d6a2583f59d14fa9ebad96eb/huggingface_hub-0.36.0-py3-none-any.whl";
    sha256 = "7bcc9ad17d5b3f07b57c78e79d527102d08313caa278a641993acddcb894548d";
  };

  dependencies = [
    filelock
    fsspec
    packaging
    pyyaml
    requests
    tqdm
    typing-extensions
  ];

  doCheck = false;
  # hf-xet is an optional download accelerator.  It is only imported lazily,
  # and we run fully offline, so do not fail the build when it is absent.
  dontCheckRuntimeDeps = true;
  pythonImportsCheck = [ "huggingface_hub" ];

  meta = with lib; {
    description = "Client library to download and publish models on the Hugging Face Hub";
    homepage = "https://huggingface.co/docs/huggingface_hub";
    license = licenses.asl20;
    platforms = platforms.linux;
  };
}
