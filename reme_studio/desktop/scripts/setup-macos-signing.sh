#!/bin/bash
set -euo pipefail
umask 077

[[ $(uname -s) == Darwin ]] || { printf 'This script requires macOS.\n' >&2; exit 1; }

name='ReMe Studio Local Signing'
keychain=$(security default-keychain -d user | sed 's/^[[:space:]]*"//; s/"[[:space:]]*$//')

identity() {
  security find-identity -v -p codesigning "$keychain" |
    awk -v name="\"$name\"" 'substr($0, index($0, "\"")) == name { print $2 }'
}

fingerprint=$(identity)
if [[ -n $fingerprint ]]; then
  printf '%s\n' "$fingerprint"
  exit 0
fi

temporary=$(mktemp -d "${TMPDIR:-/tmp}/reme-signing.XXXXXX")
trap 'rm -rf -- "$temporary"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if ! security find-certificate -c "$name" -p "$keychain" > "$temporary/certificate.pem"; then
  printf 'Creating %s in the default user keychain…\n' "$name" >&2
  cat > "$temporary/openssl.cnf" <<'CONFIG'
[req]
prompt = no
distinguished_name = subject
x509_extensions = signing
[subject]
CN = ReMe Studio Local Signing
O = ReMe Local Builds
[signing]
basicConstraints = critical, CA:FALSE
keyUsage = critical, digitalSignature
extendedKeyUsage = critical, codeSigning
subjectKeyIdentifier = hash
CONFIG
  /usr/bin/openssl req -new -x509 -newkey rsa:3072 -nodes -sha256 -days 3650 \
    -config "$temporary/openssl.cnf" -keyout "$temporary/private.pem" \
    -out "$temporary/certificate.pem" 2> "$temporary/openssl.log"
  password=$(/usr/bin/openssl rand -hex 32)
  export REME_SIGNING_IMPORT_PASSWORD="$password"
  /usr/bin/openssl pkcs12 -export -name "$name" -inkey "$temporary/private.pem" \
    -in "$temporary/certificate.pem" -out "$temporary/identity.p12" \
    -passout env:REME_SIGNING_IMPORT_PASSWORD
  security import "$temporary/identity.p12" -k "$keychain" -P "$password" -T /usr/bin/codesign >&2
  unset password REME_SIGNING_IMPORT_PASSWORD
fi

# Trust this certificate only for code signing in the current user's domain.
security add-trusted-cert -r trustRoot -p codeSign -k "$keychain" "$temporary/certificate.pem"
fingerprint=$(identity)
[[ -n $fingerprint ]] || {
  printf '%s exists but is not a valid signing identity. Check its private key and expiry in Keychain Access.\n' "$name" >&2
  exit 1
}
printf '%s\n' "$fingerprint"
