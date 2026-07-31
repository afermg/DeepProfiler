{
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-24.11";
    systems.url = "github:nix-systems/default";
    flake-utils.url = "github:numtide/flake-utils";
    flake-utils.inputs.systems.follows = "systems";
    nahual-flake.url = "github:afermg/nahual";
  };

  outputs = {
    self,
    nixpkgs,
    flake-utils,
    ...
  } @ inputs:
    flake-utils.lib.eachDefaultSystem (
      system: let
        pkgs = import nixpkgs {
          inherit system;
          config = {
            allowUnfree = true;
            cudaSupport = true;
          };
        };
        pythonForServer = pkgs.python311;
        modelPackages = rec {
          pynng = pythonForServer.pkgs.callPackage ./nix/pynng.nix {};
          nahual = pythonForServer.pkgs.callPackage (inputs.nahual-flake + "/nix/nahual.nix") {
            inherit pynng;
          };
        };
        python_with_pkgs = pythonForServer.withPackages (pp: [
          modelPackages.nahual
          pp.tensorflow
          (pp.tf-keras.overridePythonAttrs (_: {
            # The CUDA TensorFlow package exposes the same module under a
            # different distribution name than tf-keras declares.
            dontCheckRuntimeDeps = true;
          }))
          pp.numpy
          pp.pillow
          pp.trio
        ]);
        runServer = pkgs.writeScriptBin "nahual-deepprofiler" ''
          #!${pkgs.bash}/bin/bash
          export TF_USE_LEGACY_KERAS=1
          export TF_FORCE_GPU_ALLOW_GROWTH=true
          exec ${python_with_pkgs}/bin/python ${self}/server.py \
            "''${1:-tcp://0.0.0.0:5555}"
        '';
        deepprofilerApp = {
          type = "app";
          program = "${runServer}/bin/nahual-deepprofiler";
        };
      in
        with pkgs; rec {
          packages =
            modelPackages
            // pkgs.lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux {
              oci-image = import ./nix/oci-image.nix {
                inherit pkgs;
                name = "deepprofiler";
                title = "Nahual DeepProfiler";
                description = "DeepProfiler feature extraction served through Nahual";
                source = "https://github.com/afermg/DeepProfiler";
                revision = self.rev or self.dirtyRev or "unknown";
                server = runServer;
                entrypoint = deepprofilerApp.program;
                extraEnv = [
                  "TF_USE_LEGACY_KERAS=1"
                  "TF_FORCE_GPU_ALLOW_GROWTH=true"
                  "TF_CPP_MIN_LOG_LEVEL=2"
                ];
              };
            };
          inherit pythonForServer python_with_pkgs;
          scripts.runServer = runServer;
          apps = rec {
            deepprofiler = deepprofilerApp;
            default = deepprofiler;
          };
          devShells.default = mkShell {
            packages = [
              python_with_pkgs
              pkgs.cudaPackages.cudatoolkit
              pythonForServer.pkgs.scikit-image
              pythonForServer.pkgs.scikit-learn
              pythonForServer.pkgs.pyyaml
            ];
            shellHook = ''
              export TF_USE_LEGACY_KERAS=1
              export TF_FORCE_GPU_ALLOW_GROWTH=true
              export PYTHONPATH=${python_with_pkgs}/${python_with_pkgs.sitePackages}:$PYTHONPATH
            '';
          };
        }
    );
}
