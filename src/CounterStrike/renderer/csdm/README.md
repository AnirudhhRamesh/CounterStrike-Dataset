# Archived CSDM controller

This is the upstream Linux x86-64 CSDM in-game controller used by our CS2 1.41.4.1 / Steam build 22627914 configuration. The filename is upstream's name; it is not a claim that the game build is 1.41.5.2.

The binary is vendored unchanged. provenance.json records its pinned upstream commit, URL, size and SHA256. The upstream MIT license and copyright notice are included in LICENSE. SHA256SUMS is checked during Docker builds, and the runtime checks the archived binary before installing it.

The Python wheel includes this directory. The Docker image also installs the binary at /usr/local/lib/csdm/libserver_14152.so. Fleet setup copies this packaged file into the mounted Steam volume; no private S3 download is needed for the plugin. The CS2 game installation itself is separate and is not bundled here.

Keep this controller paired with the tested game build until another pairing is validated. Refreshing it requires updating the binary, provenance and checksum together and rerunning compatibility checks.
