#include <stdio.h>
#include <string.h>
#include <openssl/sha.h>
int main() {
    unsigned char d[64];
    char msg[1000];
    memset(msg, 'a', 1000);

    SHA1((const unsigned char*)msg, 1000, d);
    printf("SHA1(1000a):   "); for(int i=0;i<20;i++) printf("%02x",d[i]); printf("\n");

    SHA256((const unsigned char*)msg, 1000, d);
    printf("SHA256(1000a): "); for(int i=0;i<32;i++) printf("%02x",d[i]); printf("\n");

    SHA512((const unsigned char*)msg, 1000, d);
    printf("SHA512(1000a): "); for(int i=0;i<64;i++) printf("%02x",d[i]); printf("\n");

    // Verify against known correct values
    unsigned char exp1[20]; SHA1((const unsigned char*)"abc", 3, exp1);
    printf("\nSHA1(abc)="); for(int i=0;i<20;i++) printf("%02x",exp1[i]);
    printf(" %s\n", exp1[0]==0xa9?"PASS":"FAIL");
    return 0;
}
