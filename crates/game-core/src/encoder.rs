pub trait Encoder {
    type Info;
    type Action;

    fn tables(&self) -> &[u32];
    fn numbers(&self) -> usize;
    fn actions(&self) -> usize;
    fn slot(&self, action: &Self::Action) -> usize;
    fn encode(&self, info: &Self::Info, out: &mut Encoding);
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Encoding {
    pub rows: Vec<Feature>,
    pub numbers: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Feature {
    pub table: u8,
    pub idx: u32,
}
