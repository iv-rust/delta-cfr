#include <cstdio>
#include <unistd.h>
#include "engine.h"
int QueryEdsDatabase(const Board&, int) { return INVALID_DB_VALUE; }
void close_trice_egdb(SDatabaseInfo&) {}
void RunningDisplay(SearchInfo&, const Move&, bool) {}
static int stop = 0;
static uint64_t perft(Board b, int d) {
	MoveList l; l.FindMoves(b);
	if (d == 1) return l.numMoves;
	uint64_t n = 0;
	for (int i = 0; i < l.numMoves; i++) { Board c = b; c.DoMove(l.moves[i]); n += perft(c, d - 1); }
	return n;
}
int main(int argc, char** argv) {
	if (argc < 2 || chdir(argv[1])) return 1;
	checkerBoard.pbPlayNow = &stop;
	checkerBoard.useOpeningBook = CB_BOOK_NONE;
	int nets = InitializeNeuralNets();
	TranspositionTable::CreateHashFunction();
	int first = 0;
	for (auto net : engine.evalNets) first = std::max(first, (int)net->network.GetLayer(0)->outputCount);
	engine.searchThreadData.historyTable.Clear();
	engine.searchThreadData.Alloc(first);
	if (!engine.TTable.SetSizeMB(64)) return 2;
	InitializeGuiDatabases(engine.dbInfo);
	fprintf(stderr, "guinn: %d nets, 4-piece database %s\n", nets, engine.dbInfo.loaded ? "loaded" : "MISSING");
	if (nets != 4 || !engine.dbInfo.loaded) return 3;
	checkerBoard.bActive = true;
	Board old; bool fresh = true;
	char line[256];
	while (fgets(line, sizeof line, stdin)) {
		unsigned black, white, kings, color, limit; char kind;
		if (sscanf(line, "perft %u", &limit) == 1) { printf("%llu\n", perft(Board::StartPosition(), limit)); fflush(stdout); continue; }
		if (!strncmp(line, "new", 3)) { fresh = true; continue; }
		if (sscanf(line, "%x %x %x %u %c%u", &black, &white, &kings, &color, &kind, &limit) != 6) return 4;
		Board& b = engine.board;
		b.Bitboards.P[BLACK] = black; b.Bitboards.P[WHITE] = white; b.Bitboards.K = kings;
		b.sideToMove = color ? WHITE : BLACK;
		b.SetFlags();
		if (fresh) { b.reversibleMoves = 0; engine.TTable.Clear(); engine.NewGame(b, true); fresh = false; }
		else if (b.TotalPieces() == old.TotalPieces() && b.Bitboards.GetCheckers() == old.Bitboards.GetCheckers()) b.reversibleMoves++;
		else b.reversibleMoves = 0;
		int& n = engine.transcript.numMoves;
		engine.boardHashHistory[n] = b.CalcHashKey();
		engine.searchLimits.bEndHard = true;
		engine.searchLimits.maxDepth = kind == 'd' ? limit : EXPERT_DEPTH;
		engine.searchLimits.maxSeconds = kind == 'd' ? 1e6f : limit / 1000.0f;
		engine.searchLimits.newIterationMaxTime = engine.searchLimits.maxSeconds * .6;
		engine.computerColor = b.sideToMove;
		BestMoveInfo best = ComputerMove(b, engine.searchThreadData);
		if (best.move == NO_MOVE) return 5;
		b.DoMove(best.move);
		engine.transcript.AddMove(best.move);
		engine.boardHashHistory[n] = b.CalcHashKey();
		old = b; n++;
		printf("%x %x %x %d %d %llu\n", b.Bitboards.P[BLACK], b.Bitboards.P[WHITE], b.Bitboards.K, -best.eval, engine.searchThreadData.displayInfo.depth, engine.searchThreadData.displayInfo.nodes);
		fflush(stdout);
	}
}
