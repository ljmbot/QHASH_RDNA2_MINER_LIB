/* Test qhash_cpu_verify.c against the 12 mainnet vectors. */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

int qhash_cpu_verify(const unsigned char header[80], uint32_t nonce,
                     const unsigned char target_be[32], unsigned char final_hash_out[32]);

static int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}
static int hex_decode(const char *hex, unsigned char *out, size_t max_out) {
    size_t len = strlen(hex);
    if ((len & 1) || len / 2 > max_out) return -1;
    for (size_t i = 0; i < len / 2; i++) {
        int hi = hexval(hex[2 * i]), lo = hexval(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return -1;
        out[i] = (unsigned char)((hi << 4) | lo);
    }
    return (int)(len / 2);
}

static const char *VECTORS[][3] = {
    {"30000", "040000205cec6b9d4278019d7f6180ee8b763b61df5c14e91612485c47a0e68c0c0000004bffcd573eb7d7d5c3a4ce29a81e89991962c7c16d811ef0d8274cf45f4775c4ea982468772e331dd0120000",
     "0000001201cfbd8b1bc68ff645d1159dec8d9df4deaaeaf4127b26e055423ae8"},
    {"60000", "0400002093893b97b13069764a9677446e113d927bd968b922415e65551400000000000069a865a068d807e57b3d0c50a8fbfabec65ea43ebf81728118ba8a827130fc31a66ff568b36f1a1ac696736f",
     "0000000000000a21630593676b1516dfad401ac9da92db247849f14b1028882d"},
    {"90000", "04000020a961b4e060d51653fc1e183405bcad278b0fe5ddf06598513f05000000000000259be2bba329de617cbe4dac11f3a96d9e3c17b8b79ace5647193d9f56bfb79c5a8e026af829061acae8fb39",
     "000000000000015f508c980e9e9f29275f93ea87f5efe8cd199f268fc625cde0"},
    {"100000", "04000020bcd3d11f3353794110a0dd38a4a6991a13a2fc9b6a55c2b6db010000000000002e5b991fa53206d7389224cc82758cb09fb92581a9dc05d423cd100d801ad8a668c75f6a2c7d091ae0b90270",
     "00000000000005daca4b44930e2899f46b68be4802c60a90e761d4c5627b3dd0"},
    {"110000", "04000020b7050b1dbb22a65aa21a9091ca8c53912cd64971f3cf8ea2ed0a0000000000001382e3d09844d410c51872508da3e98ff3a08dd1a9e92c6699603a213dc899d62de2bd6a98a8121a37ef18ff",
     "000000000000043bb8fec2fac5f03b3f66518b5f404cd9d5d8e8313b5d2d0def"},
    {"115000", "040000208ebea78e4129cae42a7b6d82a0e5556084d2bbeb80d8c8b88a000000000000005c06bc526d0463948408ebebc6e17e2b0742776f34629ba3a0539e299aa4389e02ccea6ad5d90e1ad3763a75",
     "00000000000007e2df7defab58ba11b3371218ff506873d0c6cbf68395d3342d"},
    {"118000", "04000020817035e5a4c3fe046d6f4dd95066dc5537784bc2ee31c6368e02000000000000f815fadf29aee102655023fc58977c9a0de6fb02df9727ac01d947e86d9f59431a0a066b5dda0d1aab985d85",
     "00000000000000520092d73d8f0fe0ae8f085bca77bea668d520033a32a3b8df"},
    {"120000", "040000203ec20f1971866612cea8d978199ac97a571af03863659ce3d30c000000000000eb42d1d1af1ba0fe482f70a711070dd32c4861054d08f9acf763d777733f2faedc43186b81bf0d1af280560d",
     "0000000000000d8324a2cbd56d99c1bc886d064d02bac7801a86e8c3812b310e"},
    {"121000", "040000203fb34f32a74510151e0d4100dabe269a5591ec22e1e041d3a602000000000000977e8e7088b6e51c2991a2fd8081e94d8f809abe30fb35e63b8cf93ac416d22a6a6a226bd9db111a12980451",
     "00000000000006e73017d3a3f97065e6253d8157f429e2593eda37893740a0b6"},
    {"122000", "04000020d407179532e3787abf0bb6306b9975304dfce134da2aa012f40500000000000086017c4a38194a7ec053ad9b641a2efcd1b45cd7fb9710e81f7076d745cdec685d352b6b5d32101a7f26ffc4",
     "0000000000000094b34c998932a43d2fa42ac7d6cdc627c3f62b9e46c6be941a"},
    {"122500", "0400002026bba572bb25c7606d8569380ec0dd8afd4f27434ab27d7e7606000000000000d8267cdc42c6fbac44c035eb7d0d0edb9c92f771d7bf47f235e393dba8f67a9a83df2f6b0197101a443d8b0a",
     "0000000000000d1f2213efa577afafffad4f6a48daac4057739282832e8048fd"},
    {"122700", "040000205122ecd5518741cdc8e8144a5719d664d59708f08b3332510e0b0000000000007b04d27f312d94f22dfd26ab5a81ed76f7978ee9d464080bd30ae72566a987256a76316bed960f1a2b8c89bb",
     "00000000000006bc53c9443f0133d16f6ae2671d92ffc3e4af783d6e78d56014"},
};


int main(void) {
    int ok = 0;
    for (size_t vi = 0; vi < sizeof VECTORS / sizeof VECTORS[0]; vi++) {
        unsigned char header[80], want[32], target[32], got[32];
        if (hex_decode(VECTORS[vi][1], header, 80) != 80 ||
            hex_decode(VECTORS[vi][2], want, 32) != 32)
            return 2;
        uint32_t nonce = (uint32_t)header[76] | ((uint32_t)header[77] << 8) |
                         ((uint32_t)header[78] << 16) | ((uint32_t)header[79] << 24);
        /* Target: all-FF except the winning hash's top byte, so the
         * winning nonce must pass and a wrong hash must not. */
        memset(target, 0xFF, 32);
        /* Vector hashes are displayed byte-reversed (little-endian). */
        unsigned char want_rev[32];
        for (int i = 0; i < 32; i++) want_rev[i] = want[31 - i];
        int accepted = qhash_cpu_verify(header, nonce, target, got);
        int hash_match = (memcmp(got, want_rev, 32) == 0);
        printf("height %s nonce %u: accepted=%d hash_match=%d %s\n",
               VECTORS[vi][0], nonce, accepted, hash_match,
               (accepted && hash_match) ? "PASS" : "FAIL");
        ok += accepted && hash_match;
        /* Negative control: nonce+1 must not reproduce the same hash. */
        unsigned char got2[32];
        int acc2 = qhash_cpu_verify(header, nonce + 1, target, got2);
        printf("  control nonce+1: accepted=%d hash_match=%d (want hash_match=0)\n",
               acc2, memcmp(got2, want_rev, 32) == 0);
        if (memcmp(got2, want_rev, 32) == 0) return 3;
    }
    printf("%d/12 vectors verified\n", ok);
    return ok == 12 ? 0 : 1;
}
