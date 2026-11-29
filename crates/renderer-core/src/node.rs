//! 场景节点树：变换的层级。
//!
//! 实例与光源都挂在节点上，节点的世界变换是父链上各级局部变换的乘积。
//! 这一层只管变换，不持有资源——网格仍然是"上传一次、多处引用"。
//!
//! 约束：节点只能挂到**已经存在**的节点下面，挂好之后不换父级。这样节点下标
//! 天然满足"父在子前"，一次前向遍历就能算出全部世界变换，不需要递归或拓扑排序。

use glam::Mat4;

/// 节点树里的一个位置。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(usize);

impl NodeId {
    pub(crate) fn index(self) -> usize {
        self.0
    }
}

struct Node {
    local: Mat4,
    /// 上一次 `update_worlds` 的结果；未更新时是局部变换。
    world: Mat4,
    parent: Option<usize>,
    children: Vec<usize>,
}

/// 一棵节点树；节点存放顺序保证父节点一定排在子节点之前。
pub struct NodeTree {
    nodes: Vec<Node>,
    dirty: bool,
}

impl Default for NodeTree {
    fn default() -> Self {
        Self::new()
    }
}

impl NodeTree {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            dirty: false,
        }
    }

    /// 建一个没有父级的节点。
    pub fn add_root(&mut self, local: Mat4) -> NodeId {
        let id = self.nodes.len();
        self.nodes.push(Node {
            local,
            world: local,
            parent: None,
            children: Vec::new(),
        });
        NodeId(id)
    }

    /// 往已有节点下面挂一个子节点；父级不存在时返回 `None`。
    pub fn add_child(&mut self, parent: NodeId, local: Mat4) -> Option<NodeId> {
        if parent.0 >= self.nodes.len() {
            return None;
        }
        let id = self.nodes.len();
        self.nodes.push(Node {
            local,
            world: local,
            parent: Some(parent.0),
            children: Vec::new(),
        });
        self.nodes[parent.0].children.push(id);
        self.dirty = true;
        Some(NodeId(id))
    }

    /// 改一个节点的局部变换；返回 `false` 表示节点不存在。
    ///
    /// 只改局部值，世界变换在下次 [`Self::update_worlds`] 时才传播到子节点。
    pub fn set_local(&mut self, node: NodeId, local: Mat4) -> bool {
        let Some(target) = self.nodes.get_mut(node.0) else {
            return false;
        };
        if target.local == local {
            return true;
        }
        target.local = local;
        self.dirty = true;
        true
    }

    pub fn world(&self, node: NodeId) -> Option<Mat4> {
        self.nodes.get(node.0).map(|node| node.world)
    }

    /// 有任何局部变换被改过就重算一遍世界变换。
    ///
    /// 父下标一定小于子下标，所以单次前向遍历就够；节点数量在这个量级时，
    /// 全量重算比维护脏子树更省事。
    pub fn update_worlds(&mut self) {
        if !self.dirty {
            return;
        }
        for index in 0..self.nodes.len() {
            let parent_world = match self.nodes[index].parent {
                Some(parent) => self.nodes[parent].world,
                None => Mat4::IDENTITY,
            };
            self.nodes[index].world = parent_world * self.nodes[index].local;
        }
        self.dirty = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn child_composes_with_parent() {
        let mut tree = NodeTree::new();
        let parent = tree.add_root(Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0)));
        let child = tree
            .add_child(parent, Mat4::from_translation(Vec3::new(0.0, 5.0, 0.0)))
            .unwrap();
        tree.update_worlds();
        let point = tree.world(child).unwrap().transform_point3(Vec3::ZERO);
        assert_eq!(point, Vec3::new(10.0, 5.0, 0.0));
    }

    #[test]
    fn moving_parent_moves_children() {
        let mut tree = NodeTree::new();
        let parent = tree.add_root(Mat4::IDENTITY);
        let child = tree.add_child(parent, Mat4::IDENTITY).unwrap();
        tree.update_worlds();

        tree.set_local(parent, Mat4::from_translation(Vec3::new(1.0, 2.0, 3.0)));
        tree.update_worlds();
        let point = tree.world(child).unwrap().transform_point3(Vec3::ZERO);
        assert_eq!(point, Vec3::new(1.0, 2.0, 3.0));
    }

    #[test]
    fn roots_are_independent() {
        let mut tree = NodeTree::new();
        let first = tree.add_root(Mat4::from_translation(Vec3::X));
        let second = tree.add_root(Mat4::from_translation(Vec3::Y));
        tree.update_worlds();
        assert_eq!(
            tree.world(first).unwrap().transform_point3(Vec3::ZERO),
            Vec3::X
        );
        assert_eq!(
            tree.world(second).unwrap().transform_point3(Vec3::ZERO),
            Vec3::Y
        );
    }

    #[test]
    fn unknown_node_is_rejected() {
        let mut tree = NodeTree::new();
        let ghost = NodeId(42);
        assert!(tree.add_child(ghost, Mat4::IDENTITY).is_none());
        assert!(!tree.set_local(ghost, Mat4::IDENTITY));
        assert!(tree.world(ghost).is_none());
    }
}
