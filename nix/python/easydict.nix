{ lib, buildPythonPackage, fetchurl }:

buildPythonPackage rec {
  pname = "easydict";
  version = "1.14";
  format = "wheel";

  src = fetchurl {
    url = "https://files.pythonhosted.org/packages/42/ed/53e3d72924f49159deed93cba6be12ee94d4ddddc03f7c7118783a4e1409/easydict-1.14-py3-none-any.whl";
    sha256 = "5c39cce9403961b4d281767cbc7f048271d4ee7a703b40505e728807f9264082";
  };

  doCheck = false;
  pythonImportsCheck = [ "easydict" ];

  meta = with lib; {
    description = "Access dict values as attributes";
    homepage = "https://github.com/makinacorpus/easydict";
    license = licenses.lgpl3Plus;
    platforms = platforms.linux;
  };
}
