pub struct ForeignType<T>(pub T);
pub struct ForeignType2<T>(pub T);

pub trait DoNotMentionThis {}

#[diagnostic::do_not_recommend(position = "message")]
impl<T: DoNotMentionThis> Clone for ForeignType<T> {
    fn clone(&self) -> Self {
        todo!()
    }
}

pub trait MaybeMentionMe {}

#[diagnostic::do_not_recommend(position = "suggestion")]
impl<T: MaybeMentionMe> Clone for ForeignType2<T> {
    fn clone(&self) -> Self {
        todo!()
    }
}
