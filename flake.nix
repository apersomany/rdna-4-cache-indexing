{
  description = "Minimal RDNA 4 (gfx1200/gfx1201) exact cache indexing & hash analyzer";

  inputs = {
    nixpkgs.url = "https://channels.nixos.org/nixpkgs-unstable/nixexprs.tar.zst";
  };

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      packages = forAllSystems (pkgs:
        let
          clr = pkgs.rocmPackages.clr;
          rdna4-cache-probe = pkgs.stdenv.mkDerivation {
            pname = "rdna4-cache-probe";
            version = "0.1.0";
            src = ./src;

            nativeBuildInputs = [ clr ];
            buildInputs = [ clr ];

            ROCM_PATH = "${clr}";
            HIP_PATH = "${clr}";

            buildPhase = ''
              runHook preBuild
              hipcc -O3 -std=c++17 \
                --offload-arch=gfx1200 \
                --offload-arch=gfx1201 \
                rdna4_cache_probe.hip -o rdna4-cache-probe
              runHook postBuild
            '';

            installPhase = ''
              runHook preInstall
              install -Dm755 rdna4-cache-probe $out/bin/rdna4-cache-probe
              runHook postInstall
            '';

            meta = {
              description = "Exact L0/L2/MALL cache indexing and F2 hash analyzer for AMD RDNA 4";
              mainProgram = "rdna4-cache-probe";
            };
          };
        in
        {
          inherit rdna4-cache-probe;
          default = rdna4-cache-probe;
        });

      apps = forAllSystems (pkgs: {
        default = {
          type = "app";
          program = "${self.packages.${pkgs.system}.default}/bin/rdna4-cache-probe";
        };
      });

      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          packages = [
            pkgs.rocmPackages.clr
            pkgs.rocmPackages.rocminfo
          ];
          ROCM_PATH = "${pkgs.rocmPackages.clr}";
          HIP_PATH = "${pkgs.rocmPackages.clr}";
        };
      });
    };
}
