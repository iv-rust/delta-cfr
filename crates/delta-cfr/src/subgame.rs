use game_core::{Game, Hidden, Turn};

//
//
//
//
// Depth limited

pub struct DepthLimited<'a, G: Game> {
    pub game: &'a G,
    pub root: G::State,
    pub depth: u32,
    pub leaf: &'a dyn Fn(&G::State) -> f32,
}

impl<G: Game> Game for DepthLimited<'_, G> {
    type Action = G::Action;
    type Actions = G::Actions;
    type State = (G::State, u32);

    fn root(&self) -> Self::State {
        (self.root.clone(), self.depth)
    }

    fn turn(&self, (state, left): &Self::State) -> Turn {
        match self.game.turn(state) {
            Turn::Player(_) if *left == 0 => {
                let value = (self.leaf)(state);
                Turn::Over([value, -value])
            }
            turn => turn,
        }
    }

    fn legal(&self, (state, _): &Self::State) -> G::Actions {
        self.game.legal(state)
    }

    fn act(&self, (state, left): &Self::State, action: G::Action) -> Self::State {
        let used = matches!(self.game.turn(state), Turn::Player(_)) as u32;
        (self.game.act(state, action), left - used)
    }
}

impl<G: Hidden> Hidden for DepthLimited<'_, G> {
    // The depth keeps repeated positions apart, so a cycle cannot lead back to the same info
    type Info = (G::Info, u32);

    fn info(&self, (state, left): &Self::State) -> Self::Info {
        (self.game.info(state), *left)
    }
}
