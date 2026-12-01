# Steam requires nested user namespaces and mounts. Applied only to the CS2 service.
profile counterstrike-steam flags=(unconfined) {
    userns,
}
