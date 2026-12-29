#include <cstdio>
#include "cb_interface.h"
#include "enginedefs.h"
int max_depth = 99;
extern int* play; extern clock_t starttime; extern double absolute_maxtime; extern int alphabetas;
int checkers(int b[46], int color, double maxtime, char* str);
static int at(int sq) { static const int row[8] = {5,10,14,19,23,28,32,37}; return row[sq / 4] + sq % 4; }
static unsigned long long perft(int* b, int color, int d) {
	move2 l[MAXMOVES]; int n = generatecapturelist(b, l, color); if (!n) n = generatemovelist(b, l, color);
	if (d == 1) return n;
	unsigned long long t = 0;
	for (int i = 0; i < n; i++) { domove(b, l[i]); t += perft(b, CB_CHANGECOLOR(color), d - 1); undomove(b, l[i]); }
	return t;
}
static void fill(int* b, unsigned black, unsigned white, unsigned kings) {
	for (int i = 0; i < 46; i++) b[i] = i >= 5 && i <= 40 && i % 9 ? 16 : 0;
	for (int s = 0; s < 32; s++) if ((black | white) >> s & 1)
		b[at(s)] = (black >> s & 1 ? CB_BLACK : CB_WHITE) | (kings >> s & 1 ? CB_KING : CB_MAN);
}
int main() {
	char line[256], info[4096]; int b[46], stop;
	while (fgets(line, sizeof line, stdin)) {
		unsigned black, white, kings, color, limit; char kind;
		if (!strncmp(line, "new", 3)) continue;
		if (sscanf(line, "perft %u", &limit) == 1) { fill(b, 0xfff, 0xfff00000, 0); printf("%llu\n", perft(b, CB_BLACK, limit)); fflush(stdout); continue; }
		if (sscanf(line, "%x %x %x %u %c%u", &black, &white, &kings, &color, &kind, &limit) != 6) return 4;
		fill(b, black, white, kings);
		stop = 0; play = &stop; starttime = clock();
		max_depth = kind == 'd' ? limit : 99;
		absolute_maxtime = kind == 'd' ? 1e6 : limit / 1000.0;
		if (!checkers(b, color ? CB_WHITE : CB_BLACK, kind == 'd' ? 1e6 : limit / 1000.0, info)) { /* eval may be 0 */ }
		black = white = kings = 0;
		for (int s = 0; s < 32; s++) { int p = b[at(s)];
			if (p & CB_BLACK && p != 16) black |= 1u << s; if (p & CB_WHITE && p != 16) white |= 1u << s; if (p & CB_KING && p != 16) kings |= 1u << s; }
		printf("%x %x %x 0 0 %d\n", black, white, kings, alphabetas); fflush(stdout);
	}
}
