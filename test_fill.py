import unittest
import numpy as np
import fill

class RepairTest(unittest.TestCase):
    def setUp(self):
        i,j=np.mgrid[:25,:25]
        self.mesh=np.stack([4*j+20,4*i+20,np.full_like(i,63)],-1).astype('f4')
        self.volume=np.zeros((128,144,144),'u1')
        self.volume[61:66]=250
    def test_plane(self):
        p=self.mesh.copy();p[5:17,6:18]=-1;original=p.copy()
        q,base,info=fill.repair(p,self.volume)
        self.assertEqual(info[0]['status'],'proposed')
        np.testing.assert_array_equal(original,p)
        np.testing.assert_allclose(q,self.mesh,atol=.01)
        np.testing.assert_allclose(base,self.mesh,atol=.01)
    def test_skip(self):
        p=self.mesh.copy()
        p[0:4,1:6]=-1;p[7:10,8:19]=-1;p[7,8]=self.mesh[7,8]
        q,_,info=fill.repair(p,self.volume)
        self.assertEqual([r['status'] for r in info],['border','nonrectangular'])
        np.testing.assert_array_equal(p,q)
    def test_empty(self):
        p=self.mesh.copy();p[4:11,7:13]=-1
        q,_,info=fill.repair(p,self.volume*0)
        self.assertIn('No surface',info[0]['status'])
        np.testing.assert_array_equal(q,p)
if __name__=='__main__':unittest.main()
