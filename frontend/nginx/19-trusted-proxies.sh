#!/bin/sh
set -efu

output_dir=${NGINX_ENVSUBST_OUTPUT_DIR:-/etc/nginx/conf.d}
output="$output_dir/01-trusted-proxies.conf"
temporary=$(mktemp "$output.XXXXXX")
trap 'rm -f "$temporary"' EXIT HUP INT TERM

is_digits() {
    case "$1" in
        ''|*[!0-9]*) return 1 ;;
    esac
    return 0
}

is_valid_ipv4_addr() {
    addr=$1
    case "$addr" in
        .*|*.|*..*) return 1 ;;
    esac
    old_ifs=$IFS
    IFS='.'
    # shellcheck disable=SC2086
    set -- $addr
    IFS=$old_ifs
    [ "$#" -eq 4 ] || return 1
    for octet in "$@"; do
        is_digits "$octet" || return 1
        case "$octet" in
            0[0-9]*) return 1 ;;
        esac
        [ "$octet" -le 255 ] || return 1
    done
    return 0
}

is_valid_ipv6_groups() {
    part=$1
    [ -n "$part" ] || { printf '0\n'; return 0; }
    case "$part" in
        :*|*:|*::*) return 1 ;;
    esac
    old_ifs=$IFS
    IFS=':'
    # shellcheck disable=SC2086
    set -- $part
    IFS=$old_ifs
    for grp in "$@"; do
        case "$grp" in
            ''|*[!0-9a-fA-F]*|?????) return 1 ;;
        esac
        [ "${#grp}" -ge 1 ] && [ "${#grp}" -le 4 ] || return 1
    done
    printf '%s\n' "$#"
}

is_valid_ipv6_addr() {
    addr=$1
    case "$addr" in
        *:::*) return 1 ;;
        *:* ) ;;
        *) return 1 ;;
    esac
    case "$addr" in
        *::*)
            left=${addr%%::*}
            right=${addr#*::}
            case "$right" in
                *::*) return 1 ;;
            esac
            left_count=$(is_valid_ipv6_groups "$left") || return 1
            right_count=$(is_valid_ipv6_groups "$right") || return 1
            [ $((left_count + right_count)) -lt 8 ] || return 1
            ;;
        *)
            count=$(is_valid_ipv6_groups "$addr") || return 1
            [ "$count" -eq 8 ] || return 1
            ;;
    esac
    return 0
}

validate_trusted_proxy_cidr() {
    candidate=$1
    case "$candidate" in
        */*/*) return 1 ;;
        */*)
            ip_part=${candidate%/*}
            prefix=${candidate#*/}
            is_digits "$prefix" || return 1
            case "$prefix" in
                0*) return 1 ;;
            esac
            has_prefix=1
            ;;
        *)
            ip_part=$candidate
            prefix=""
            has_prefix=0
            ;;
    esac

    if is_valid_ipv4_addr "$ip_part"; then
        if [ "$has_prefix" -eq 1 ]; then
            [ "$prefix" -ge 8 ] && [ "$prefix" -le 32 ] || return 1
        fi
        return 0
    fi
    if is_valid_ipv6_addr "$ip_part"; then
        if [ "$has_prefix" -eq 1 ]; then
            [ "$prefix" -ge 16 ] && [ "$prefix" -le 128 ] || return 1
        fi
        return 0
    fi
    return 1
}

validated_cidrs=""
if [ -n "${AL_MEDLIT_TRUSTED_PROXY_CIDRS:-}" ]; then
    for network in $AL_MEDLIT_TRUSTED_PROXY_CIDRS; do
        if ! validate_trusted_proxy_cidr "$network"; then
            printf 'Invalid trusted proxy address or unrestricted network: %s\n' "$network" >&2
            exit 1
        fi
        validated_cidrs="$validated_cidrs $network"
    done
fi

{
    printf '%s\n' '# Generated from AL_MEDLIT_TRUSTED_PROXY_CIDRS.'
    printf '%s\n' 'geo $realip_remote_addr $al_medlit_trusted_proxy {'
    printf '%s\n' '    default 0;'
    for network in $validated_cidrs; do
        printf '    %s 1;\n' "$network"
    done
    printf '%s\n' '}'
    if [ -n "$validated_cidrs" ]; then
        printf '%s\n' 'real_ip_header X-Forwarded-For;' 'real_ip_recursive on;'
        for network in $validated_cidrs; do
            printf 'set_real_ip_from %s;\n' "$network"
        done
    fi
    cat <<'EOF'
map $http_x_forwarded_proto $al_medlit_client_proto {
    default $scheme;
    "http" "http";
    "https" "https";
}
map $al_medlit_trusted_proxy $al_medlit_forwarded_proto {
    1 $al_medlit_client_proto;
    default $scheme;
}
map $al_medlit_trusted_proxy $al_medlit_forwarded_for {
    1 $proxy_add_x_forwarded_for;
    default $remote_addr;
}
EOF
} > "$temporary"
mv "$temporary" "$output"
